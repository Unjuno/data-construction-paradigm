import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R65.run import np,HAZARDS,table,policies,source,filtering,histories,profile,LAWS

TEST = (1/512,1/64,1/32,1/4)


def mixture(lr):
    prior = np.full((4,len(lr)),.5)
    weights = np.full_like(prior,.25)
    log_bf = np.zeros_like(prior)
    hazards = np.array(HAZARDS)[:,None]
    out = np.empty((3,*lr.shape))
    for i,r in enumerate(lr.T):
        out[0,:,i] = (weights*prior).sum(0)
        out[1,:,i] = prior.mean(0)
        out[2,:,i] = prior[1]
        bf = 1+prior*(r-1)
        weights *= bf
        weights /= weights.sum(0)
        log_bf += np.log(bf)
        prior = hazards+(1-2*hazards)*prior*r/bf
    assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1
    return out,weights,log_bf


def trial(seed,tab,paths):
    start = perf_counter()
    models,_,ratio = source(seed,paths)
    train = perf_counter()-start
    losses = np.array([profile(tab,paths,models,l) for l in LAWS])
    for hazard in TEST:
        law,h,k = histories(seed,hazard)
        lr = ratio[h,k+8]
        start = perf_counter()
        (mix,static,fixed),weights,bf = mixture(lr)
        cost = perf_counter()-start
        np.testing.assert_allclose(fixed,filtering(lr),atol=1e-12)
        a,b,c = losses[law].transpose(2,0,1)
        def mse(w):
            return np.mean(w*a+(1-w)*b-w*(1-w)*(2*(a+b)-4*c))
        yield [seed,hazard,mse(mix),mse(static),mse(fixed),c.mean(),mse(filtering(lr,hazard)),
               *weights.mean(1),*bf.mean(1),train,cost]


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    paths = policies()['fixed8']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed hazard mix static fixed blend supplied p0 p128 p16 p2 log0 log128 log16 log2 train_s filter_s'.split())
        for s in range(6600,6632):
            out.writerows(trial(s,tab,paths))
