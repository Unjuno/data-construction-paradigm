import sys
from pathlib import Path
import csv
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R113.run import np,groups,match,design,moments,estimate,fit,predict,reference,hits,SIZES,sample

NAMES = ('parity','learn','rematch')


def lock(seed):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    original = np.random.default_rng([seed,113]).permutation(128)
    xs,ys,ms,cs,times = [],[],[],[],[]
    for L in SIZES:
        x,p,o,_,pairs,_ = sample(rng,L,2048,.5)
        other = original if L==4 else np.random.default_rng([seed,114,L]).permutation(128)
        m,c,dt = [],[],[]
        for perm in (original,other):
            slots = pairs[:,perm]
            clock = perf_counter()
            fresh = groups(match(slots[:256]))
            dt.append(perf_counter()-clock)
            if L==4:
                initial = fresh
            for mask in (np.arange(128)%2==0,initial,fresh):
                h = np.column_stack([slots[:,v].mean(1)-1 for v in (mask,~mask)])
                np.testing.assert_array_equal(h.mean(1),x[:,0])
                m.append(moments(h))
                old = mask[np.argsort(perm)]
                c.append(np.mean(old[:64]!=old[64:]))
        xs.append(x)
        ys.append(hits(rng,L,p,o))
        ms.append(m)
        cs.append(c)
        times.append(dt)
    x,y = np.vstack(xs),np.concatenate(ys).astype(float)
    shared = perf_counter()-start
    for i in range(6):
        clock = perf_counter()
        params = estimate(np.array(ms)[:,i])
        model = fit(design(x,'learn',params),y)
        cost = perf_counter()-clock
        seconds = np.array(times)[:,i//3]
        search = [0,seconds[0],seconds.sum()][i%3]
        yield seed,i//3,NAMES[i%3],params,model,np.array(cs)[:,i],shared,cost,search


if __name__=='__main__':
    rows = [r for seed in range(11400,11432) for r in lock(seed)]
    start = perf_counter()
    _,t = reference(32)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed shift name cut4 cut6 cut8 cut10 cut12 slope mse mae shared_s fit_s search_s test_s pred_s audit_s'.split())
        for seed,shift,name,params,model,cuts,shared,cost,search in rows:
            if shift==0 and name=='parity':
                clock = perf_counter()
                x,_,o,k,_,_ = sample(np.random.default_rng([seed,1]),32,4096,.5)
                y = t[(o<0).astype(int),k+4]
                test_s = perf_counter()-clock
            clock = perf_counter()
            err = predict(model,design(x,'learn',params))-y
            out.writerow([seed,shift,name,*cuts,params[1][0,0],np.mean(err**2),np.abs(err).mean(),
                          shared,cost,search,test_s,perf_counter()-clock,audit])
