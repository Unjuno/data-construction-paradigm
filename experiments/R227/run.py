import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R225.run import np,draw,laws,counts

ROOT = Path(__file__).resolve().parents[1]


def signed(p,c,m):
    prob = np.exp(c@np.log(p).T+m[:,None])
    np.testing.assert_allclose(prob.sum(0),1,atol=1e-10,rtol=0)
    a,b = np.split(prob,2,axis=1)
    return (a.mean(1)-b.mean(1))/2


def trial():
    old = np.genfromtxt(ROOT/'R225/shortlist.csv',delimiter=',',names=True)
    c,m = counts(32)
    src = laws(12,.6)
    test = [laws(32,r) for r in (.35,.85)]
    for seed in range(22500,22564):
        codes = draw(np.random.default_rng(seed),264)
        for arm in range(3):
            row = old[(old['arm']==arm)&(old['seed']==seed)][0]
            M = np.eye(4)[codes[int(row['idx'])]]
            start = perf_counter()
            delta = signed(src@M,c,m)
            decision = np.sign(delta)
            setup = perf_counter()-start
            for rho,key,p in zip((.35,.85),('low','high'),test):
                start = perf_counter()
                z = signed(p@M,c,m)
                oracle = .5+abs(z).sum()/2
                accuracy = .5+decision@z/2
                regret = abs(z[decision*z<0]).sum()+abs(z[decision==0]).sum()/2
                np.testing.assert_allclose([oracle,oracle-accuracy],[row[key],regret],atol=1e-12,rtol=0)
                yield [seed,arm,rho,row['idx'],oracle,accuracy,regret,setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm rho idx oracle accuracy regret setup_s audit_s'.split())
        out.writerows(trial())
