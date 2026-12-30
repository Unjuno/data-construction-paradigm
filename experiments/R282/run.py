import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R281.run import F,population,evidence,np

REDRAW = np.array([[1,0,3,0],[0,2,0,2]]*2)/4
AGREE = np.array([2,1,0,0])


def transport(p,t):
    K = (1-t)*np.eye(4)+t*REDRAW
    return K.T@p@K


def correlation(p):
    return (p@(AGREE)+AGREE@p).sum()/3-1/3


def train(seed,p):
    rng = np.random.default_rng(seed)
    obs = np.stack([rng.multinomial(65536,q.ravel()) for q in p]).reshape(2,4,4)
    est = (obs+obs.transpose(0,2,1))/131072
    e = evidence(est)
    return est,e.clip(min=0).sum(2).argmax(1),e>0


def trial():
    source = population(F(1,4))
    start = perf_counter()
    policies = [(seed,*train(seed,source)) for seed in range(29200,29328)]
    fit = perf_counter()-start
    for k in (5,7,11,15,20):
        r = F(k,20)
        p = population(r)
        t = float((4*r-1)/3)
        np.testing.assert_allclose(transport(source,t),p,rtol=0,atol=1e-14)
        np.testing.assert_allclose(correlation(p.mean(0)),.5*(1-float(r)),atol=1e-14)
        truth = evidence(p)
        for seed,est,route,rule in policies:
            start = perf_counter()
            rng = np.random.default_rng([seed,k])
            obs = rng.multinomial(512,p.mean(0).ravel()).reshape(4,4)/512
            guess = np.clip(1-correlation(obs)/correlation(est.mean(0)),0,1)
            update = evidence(transport(est,guess))>0
            cost = perf_counter()-start
            idx = np.arange(4),route
            def score(mask):
                return (truth*mask).sum(2)[idx].sum()
            yield [seed,float(r),t,guess,score(rule),score(update),score(evidence(transport(est,t))>0),
                   (truth[:,0]*update[:,0]).sum(),fit,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate extra guess frozen adapted known fixed fit_s cal_s'.split())
        out.writerows(trial())
