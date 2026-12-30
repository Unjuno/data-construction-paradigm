import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R203.run import np,ordered,A,B,SIZES,softmax,logsumexp

i,j,k = np.indices((3,3,3)).reshape(3,-1)
a,b = (i==j).astype(int),(j==k).astype(int)
MAPS = dict(raw=np.eye(27),bits=np.eye(4)[2*a+b],total=np.eye(3)[a+b],one=np.eye(2)[a])


def population(rho):
    return np.stack([ordered(.5+k/256,rho,[pair],m)
                     for pair in A+B for m in range(2) for k in range(-4,5)])


def posterior(x,ll):
    logits = (x@ll).reshape(-1,2,54)
    return softmax(logsumexp(logits,axis=2),axis=1)


def trial():
    for rho in (.45,.75):
        start = perf_counter()
        laws = population(rho)
        models = {}
        for key,M in MAPS.items():
            p = laws@M
            np.testing.assert_allclose(p.sum(1),1)
            assert (p>0).all()
            if key in ('total','one'):
                blocks = p.reshape(6,18,-1)
                order = [3,4,5] if key=='total' else [5,3,4]
                np.testing.assert_allclose(blocks[:3],blocks[order],atol=1e-12,rtol=0)
            models[key] = np.log(p).T
        setup = perf_counter()-start
        for seed in range(20400,20432):
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            label = state//54
            counts = np.zeros((len(state),27),int)
            for prev,n in zip((0,*SIZES),SIZES):
                start = perf_counter()
                counts += rng.multinomial(n-prev,laws[state])
                gen = perf_counter()-start
                for key,M in MAPS.items():
                    start = perf_counter()
                    x = counts if key=='raw' else counts@M
                    encode = perf_counter()-start
                    start = perf_counter()
                    post = posterior(x,models[key])
                    cost = perf_counter()-start
                    if key in ('total','one'):
                        np.testing.assert_allclose(post,.5,atol=1e-10,rtol=0)
                    pred = post[:,1]>.5+1e-12
                    yield [rho,seed,n,key,post.max(1).mean(),(pred==label).mean(),setup,gen,encode,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed n arm accuracy realized setup_s gen_s encode_s likelihood_s'.split())
        out.writerows(trial())
