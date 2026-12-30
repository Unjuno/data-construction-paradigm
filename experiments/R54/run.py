from collections import defaultdict
from math import comb
from pathlib import Path
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R53.run import np,world,fixed,posterior,known_risk


def history(cap,lead):
    active = {(0,0):1}
    stopped = {}
    for d in range(1,cap+1):
        nxt = defaultdict(int)
        for (h,k),count in active.items():
            for state in ((h,k),(h+1,k+1),(h+1,k-1)):
                nxt[state] += count
        active = {}
        for (h,k),count in nxt.items():
            if d==cap or abs(k)>=lead:
                stopped[d,h,k] = count
            else:
                active[h,k] = count
    return stopped


def table(L,B,cap):
    p,t = world(L)
    for d in range(cap+1):
        for h in range(d+1):
            m = fixed(p,B,d,h)/comb(d,h)
            mu = posterior(m,t)
            scale = m.sum(1)@((mu[:,0]-mu[:,1])**2)/len(p)
            yield (d,h),(m.sum(0),known_risk(m,t),scale)


def evaluate(tab,paths,e):
    total = 0
    mse = probes = 0.
    for (d,h,k),count in paths.items():
        up = (h+k)//2
        down = h-up
        a = e**down*(1-e)**up
        b = e**up*(1-e)**down
        if a+b==0:
            continue
        prob,base,scale = tab[d,h]
        weight = count*(a+b)/2
        total += weight*prob
        probes += weight*d*prob.mean()
        mse += weight*(base+scale*a*b/(a+b)**2)
    return mse,probes,abs(total-1).max()


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    policies = {'fixed0':{(0,0,0):1}}
    policies.update({f'fixed{i}':history(i,9) for i in range(1,9)})
    policies.update({f'lead{i}':history(8,i) for i in (1,2)})
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('error policy risk probes transitions residual'.split())
        for e in (0,.01,.05,.1,.2,.4,.5):
            for name,paths in policies.items():
                risk,probes,res = evaluate(tab,paths,e)
                out.writerow([e,name,risk,probes,2*(8192-probes),res])
