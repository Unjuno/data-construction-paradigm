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


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(17000,17032):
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
                data = np.stack(rows,axis=1)[:4096].reshape(-1,4)
            z,e,d,alpha = data.T
            def gate(q):
                return np.clip((q-lo)/(hi-lo),0,1)
            for n in SIZES:
                w = gate(peers(z,n))
                np.testing.assert_allclose(w[0],gate(z[1:n].mean()))
                loss = [np.mean((e+u*d)**2) for u in (w,w.mean(),.5)]
                perm = loss[1]+w.var()*np.mean(d*d)
                np.testing.assert_allclose(perm,np.mean(e*e+2*w.mean()*e*d+(w*w).mean()*d*d))
                loss.extend([perm,w.mean(),w.std()])
                rho = .3+.6*alpha
                cov = np.mean((rho-rho.mean())*(peers(rho,n)-rho.mean()))
                group = gate(np.repeat(z.reshape(-1,n).mean(1),n))
                yield [seed,mixed,n,cov,np.mean((e+group*d)**2),*loss,abs(w-alpha).mean(),setup,perf_counter()-start_eval,ref,start_eval-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed iid n cov group peer pooled midpoint permutation mean sd mae setup_s cumulative_s ref_s elapsed_s'.split())
        out.writerows(trial())
