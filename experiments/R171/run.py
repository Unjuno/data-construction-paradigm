import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R167.run import np,train,batch,targets,equality

SIZES = (64,)


def peers(z,n):
    groups = z.reshape(-1,n)
    return ((groups.sum(1,keepdims=True)-groups)/(n-1)).ravel()


def reliability(z,n):
    g = z.reshape(-1,n)
    between = g.mean(1).var(ddof=1)
    noise = g.var(1,ddof=1).mean()/n
    return np.clip(1-noise/between,0,1) if between>0 else 0.


def trial():
    assert reliability(np.ones(128),64)==0
    assert reliability(np.repeat([0.,1.],64),64)==1
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(17100,17132):
        start = perf_counter()
        (a,lo),(b,hi) = [train(seed,p) for p in (.3,.9)]
        setup = perf_counter()-start
        start = perf_counter()
        rows = []
        for split,p in [(170,.45),(171,.75)]:
            x,y,_ = batch(seed,32,split,8192,p,tables[p])
            low,high = [np.clip(x@v,0,1) for v in (a,b)]
            rows.append(np.column_stack([equality(x),low-y,high-low,np.full(len(y),(p-.3)/.6)]))
        for mixed in (0,1):
            start_eval = perf_counter()
            if mixed:
                choice = np.random.default_rng([17099,seed]).integers(2,size=8192)
                data = np.stack(rows)[choice,np.arange(8192)]
            else:
                data = np.vstack([r[:4096] for r in rows])
            z,e,d,alpha = data.T
            def gate(q):
                return np.clip((q-lo)/(hi-lo),0,1)
            for n in SIZES:
                w = gate(peers(z,n))
                np.testing.assert_allclose(w[0],gate(z[1:n].mean()))
                loss = [np.mean((e+u*d)**2) for u in (w,w.mean(),.5)]
                r = reliability(z,n)
                for f in (r,.5):
                    u = w.mean()+f*(w-w.mean())
                    loss.append(np.mean((e+u*d)**2))
                yield [seed,mixed,n,r,*loss,setup,perf_counter()-start_eval,ref,start_eval-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed iid n fraction peer pooled midpoint adaptive half setup_s cumulative_s ref_s elapsed_s'.split())
        out.writerows(trial())
