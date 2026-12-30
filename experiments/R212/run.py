import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R211.run import np,ordered,A,B,PERM,pairs,distances,signature
from R209.run import search,MAPS,population,posterior
from R205.run import draw

ARMS = ('fourier','pair','naive','oracle','bits')


def prepare(seed,laws):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    a,b = np.split(laws,2)
    x,y,z = [rng.multinomial(64,p[rng.integers(54,size=4096)]).astype(float) for p in (a,b,a)]
    gen = perf_counter()-start
    start = perf_counter()
    p,q,r = [pairs(v,64) for v in (x,y,z)]
    pid,pc = [distances(p,t).argmin() for t in (q,r)]
    E = p-q
    pair_s = perf_counter()-start
    start = perf_counter()
    w = rng.normal(size=(27,16))/.10
    fx = signature(x,w)
    fid,fc = [np.argmin([np.sum((fx-signature(v[:,i],w))**2) for i in PERM]) for v in (y,z)]
    fft_s = perf_counter()-start
    results = []
    for j in (fid,pid,-1,5):
        if j==0:
            init = draw(np.random.default_rng([205,seed]),1)[0]
            results.append((np.eye(4)[init],1,0,0))
        else:
            obj = E if j<0 else (E-E[np.ix_(PERM[j],PERM[j])])/2
            maps,n,gs,rs = search(seed,obj)
            results.append((maps[1],n,gs,rs))
    results.append((MAPS['bits'],0,0,0))
    return (fid,fc,pid,pc,gen,pair_s,fft_s),results


def trial():
    laws = np.stack([ordered(.5+k/96,.6,[pair],m) for pair in A+B for m in (0,1) for k in range(-4,5)])
    runs = [(s,*prepare(s,laws)) for s in range(21200,21232)]
    for rho in (.45,.75):
        p = population(rho)
        for seed,info,arms in runs:
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            for arm,(M,n,gs,rs) in zip(ARMS,arms):
                start = perf_counter()
                post = posterior(counts@M,np.log(p@M).T)
                cost = perf_counter()-start
                yield [rho,seed,arm,*info,'m'+''.join(map(str,M.argmax(1))),post.max(1).mean(),
                       (post.argmax(1)==state//54).mean(),n,gs,rs,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm fid fc pid pc gen_s pair_s fourier_s code accuracy realized candidates greedy_s unused_s eval_s'.split())
        out.writerows(trial())
