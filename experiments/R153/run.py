import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R152.run import np,learn,scores,SLOTS,PERM,references,population
from R149.run import infer,simulate


def draw(seed,m,namespace=153,n=8192):
    rng = np.random.default_rng([namespace,seed,m])
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    v = rng.integers(6,size=(n,1))
    x = simulate(rng,.5+k/256,np.full(n,m),16)
    aux = rng.choice(27,size=x.shape,p=population(32).mean(0))
    b = np.column_stack([np.ones(n),np.full(n,1/32),o/32])
    return x,PERM[v,x],PERM[v,aux],v,b,references(32)[k+4,(o<0).astype(int),m]


def align(z,d,v,lik):
    a = lik[d].sum(1)
    j = (a>=a.max(1,keepdims=True)-1e-11).argmax(1)[:,None]
    return PERM[j,z],(SLOTS[v,SLOTS[j,1]]==1).mean()


def trial():
    start = perf_counter()
    models = [(s,list(learn(s))[:2],scores(s)) for s in range(14700,14732)]
    setup = perf_counter()-start
    for seed,(ordinary,inv),lik in models:
        for m in range(2):
            clock = perf_counter()
            x,z,d,v,b,y = draw(seed,m)
            measure = perf_counter()
            own,c = align(z,z,v,lik)
            aux,q = align(z,d,v,lik)
            predict = perf_counter()
            losses = [np.mean((infer(u,b,*r[2:4])-y)**2)
                      for u,r in [(own,ordinary),(aux,ordinary),(z,ordinary),(x,ordinary),(z,inv)]]
            yield [seed,m,c,q,*losses,setup,measure-clock,predict-measure,perf_counter()-predict]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed law center external own aux raw informed invariant setup_s draw_s align_s predict_s'.split())
        w.writerows(trial())
