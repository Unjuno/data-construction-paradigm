import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R271.run import channel,np,dual,DEN,product


def switch(c):
    return (c>0).all(-1)&(5*c[...,0]*c[...,1]>c[...,2])


def trial():
    bits,m = dual()
    p = (m/DEN).reshape((2,)+(4,)*6)
    x = (bits@np.array([2,1])).reshape(-1,2,3)
    same = x[:,:,[0,1,0]]==x[:,:,[1,2,2]]
    parity = same[:,:,0]==same[:,:,1]
    ends = same[:,:,2]
    cache = {}
    for r in product((0,.25,.75),repeat=6):
        q = np.stack([channel(v,r).ravel() for v in p])
        w = q.mean(0)
        c = (4*(w@same.reshape(len(w),6)).reshape(2,3)-1)/3
        oracle = np.array(r)[[1,4]]<.5
        np.testing.assert_array_equal(switch(c),oracle)
        scores = {}
        for use in product((False,True),repeat=2):
            signs = np.where(use,parity,ends)
            scores[use] = (q[1]-q[0])[signs[:,0]==signs[:,1]].sum()
        assert scores[tuple(oracle)]==abs(q[1]-q[0]).sum()/2
        cache[r] = w,oracle,scores
    for seed in range(28328,28840):
        rng = np.random.default_rng(seed)
        r = tuple(rng.choice([0,.25,.75],size=6))
        w,oracle,scores = cache[r]
        start = perf_counter()
        obs = same[rng.choice(len(w),2048,p=w)].cumsum(0)
        gen = perf_counter()-start
        for n in (128,512,2048):
            start = perf_counter()
            use = switch((4*obs[n-1]/n-1)/3)
            cost = perf_counter()-start
            yield [seed,n,*r,int(np.array_equal(use,oracle)),4+use.sum(),scores[tuple(use)],
                   scores[False,False],scores[True,True],scores[tuple(oracle)],gen,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n a b c d e f correct states learned ends parity oracle gen_s fit_s'.split())
        out.writerows(trial())
