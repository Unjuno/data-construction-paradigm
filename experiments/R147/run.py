import sys
from pathlib import Path
from time import perf_counter
from itertools import permutations
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R146.run import np,channels,population,references,inputs,joint,losses,histogram
from R143.run import sample,hits,design,SIZES,fit,predict
from R140.run import conditional,projected,spectral,data,covariance

SEQ = np.indices((3,3,3)).reshape(3,-1).T
GROUP = np.unique(np.sort(SEQ,axis=1),axis=0,return_inverse=True)[1].ravel()
MAP = np.eye(10)[GROUP]
PERM = np.stack([SEQ[:,p]@np.array([9,3,1]) for p in permutations(range(3))])


def discover(x,y,invariant):
    m = MAP if invariant else np.eye(27)
    a,b = [m.T@covariance(z)@m for z in (x,y)]
    freq = np.bincount(np.vstack((x,y)).ravel(),minlength=27)@m
    t = spectral(projected(a,b))[0].astype(int)
    d = conditional(t,(a+b)/2,freq)
    return (np.stack([t,d])@m.T).astype(int)


def source(seed):
    for L in SIZES:
        x,_,(p,k,o,mode) = sample(seed,L)
        y = hits(np.random.default_rng([seed,137,L]),L,p,o,mode)
        base = np.column_stack([np.ones(len(o)),np.full(len(o),1/L),o/L])
        yield x,base,y


def learn(seed):
    clock = perf_counter()
    a,b = [data([seed,L],L,n=128)[0] for L in (4,8)]
    raw = discover(a,b,False)
    inv = discover(a,b,True)
    x,base,y = [np.concatenate(v) for v in zip(*source(seed))]
    shared = perf_counter()-clock
    for name,m in [('ordinary',raw),('invariant',inv),('augmented',raw)]:
        start = perf_counter()
        z = PERM[np.random.default_rng([seed,147]).integers(6,size=x.shape),x] if name=='augmented' else x
        bits = m[:,z]
        f = bits.mean(2).T
        h = (bits[0]*bits[1]).mean(1,keepdims=True)
        model = fit(design(base,f,h,0,1),y)
        yield seed,name,m,model,shared,perf_counter()-start


def trial():
    locked = [r for seed in range(14700,14732) for r in learn(seed)]
    counts,mult = histogram(16,4)
    table = references(32)
    laws = channels(population(32))
    for seed,name,m,model,shared,cost in locked:
        clock = perf_counter()
        preds = [predict(model,inputs(counts,o)) for o in (1,-1)]
        for sensor in ('aligned','scrambled'):
            prob,_ = joint(laws[sensor],*m,counts,mult)
            result = np.mean([losses(prob,table[:,i,:].reshape(-1),pred)[1] for i,pred in enumerate(preds)],0)
            if sensor=='aligned':
                ref = result
            elif name=='invariant':
                np.testing.assert_allclose(result,ref,atol=1e-12,rtol=0)
            yield [seed,name,sensor,*result[:3],shared,cost,perf_counter()-clock,
                   *[''.join(map(str,v)) for v in m]]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm sensor mse base excess shared_s fit_s cumulative_s T D'.split())
        out.writerows(trial())
