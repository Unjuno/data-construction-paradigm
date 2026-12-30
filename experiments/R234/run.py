import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R231.run import np,ROOT,TRAIN,TEST,sample,features,signed,laws,counts
from R233.run import R,SWAP


def winners():
    with open(ROOT/'R233/constrained.csv') as f:
        return {(int(row['seed']),int(row['arm'])):np.eye(4)[list(map(int,row['code'][1:]))]
                for row in csv.DictReader(f)}


def trial():
    maps = winners()
    c,m = counts(32)
    src = {r:laws(12,r) for r in TRAIN}
    targets = [laws(32,r) for r in TEST]
    for seed in range(23400,23464):
        start = perf_counter()
        x,y = sample(seed,0,src)
        rng = np.random.default_rng([234,seed])
        w = rng.normal(size=(4,256))/.1
        b = rng.uniform(0,2*np.pi,256)
        gen = perf_counter()-start
        for arm in range(2):
            M = maps[seed-100,arm]
            start = perf_counter()
            z = x@M
            F = features(z,np.eye(4),w,b)
            G,h = F.T@F/len(y),F.T@y/len(y)
            beta = np.linalg.solve(G+.001*np.eye(256),h)
            base = perf_counter()-start
            start = perf_counter()
            v = z[:,SWAP] if arm else x[:,R]@M
            H = features(v,np.eye(4),w,b)
            aug = np.linalg.solve((G+H.T@H/len(y))/2+.001*np.eye(256),
                                  (h-H.T@y/len(y))/2)
            extra = perf_counter()-start
            np.testing.assert_array_equal(v,x[:,R]@M)
            start = perf_counter()
            f = features(c,np.eye(4),w,b)
            rules = np.where(f@np.stack([beta,aug]).T>0,-1.,1.)
            delta = np.stack([signed(p@M,c,m) for p in targets])
            scores = .5+delta@rules/2
            audit = perf_counter()-start
            for j in range(2):
                yield [seed,arm,j,*scores[:,j],gen,base,extra,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm aug low mid high gen_s base_s extra_s audit_s'.split())
        out.writerows(trial())
