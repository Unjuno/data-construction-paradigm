import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R280.run import F,tables,utility,np,evidence


def population(r):
    return np.array(tables(r)[3,3],float).transpose(2,0,1)


def train(seed,p):
    rng = np.random.default_rng(seed)
    obs = np.stack([rng.multinomial(65536,q.ravel()) for q in p]).reshape(2,4,4)
    est = evidence((obs+obs.transpose(0,2,1))/131072)
    return est.clip(min=0).sum(2).argmax(1),est>0


def trial():
    p = population(F(1,4))
    start = perf_counter()
    policies = [(seed,*train(seed,p)) for seed in range(29000,29128)]
    fit = perf_counter()-start
    for k in (0,3,5,7,9,11,15,20):
        start = perf_counter()
        r = F(k,20)
        truth = evidence(population(r))
        ref,base = utility(r)
        for i in range(4):
            for j in range(2):
                np.testing.assert_allclose(truth[i,j],np.array(ref[i,j+2],float),atol=1e-15,rtol=0)
        opt = truth.clip(min=0).sum(2)
        for seed,route,rule in policies:
            scores = (truth*rule).sum(2)
            idx = np.arange(4),route
            yield [seed,float(r),scores[idx].sum(),scores[:,0].sum(),float(base),
                   opt[idx].sum(),opt.max(1).sum(),fit,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate learned fixed informed route optimal fit_s cumulative_s'.split())
        out.writerows(trial())
