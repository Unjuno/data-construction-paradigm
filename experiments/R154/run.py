import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R152.run import np,learn,scores,SLOTS,PERM,references,population
from R149.run import infer,simulate


from R153.run import align


def trial():
    start = perf_counter()
    models = [(s,next(learn(s)),scores(s)) for s in range(15400,15432)]
    setup = perf_counter()-start
    table = references(32)
    n = 8192
    for seed,r,lik in models:
        for m in range(2):
            clock = perf_counter()
            rng = np.random.default_rng([154,seed,m])
            k = rng.integers(-4,5,n)
            o = rng.choice([-1,1],n)
            v = rng.integers(6,size=(n,1))
            blocks = np.split(PERM[v,simulate(rng,.5+k/256,np.full(n,m),32)],2,axis=1)
            b = np.column_stack([np.ones(n),np.full(n,1/32),o/32])
            y = table[k+4,(o<0).astype(int),m]

            def risk(x):
                return np.mean((infer(x,b,*r[2:4])-y)**2)

            rows = []
            for i,z in enumerate(blocks):
                own,c = align(z,z,v,lik)
                other,q = align(blocks[1-i],z,v,lik)
                assert c==q
                rows.append([c,risk(own),risk(other),risk(z)])
            yield [seed,m,*np.mean(rows,0),setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed law center own cross raw setup_s eval_s'.split())
        w.writerows(trial())
