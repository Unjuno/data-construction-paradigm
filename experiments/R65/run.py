import sys
import csv
from pathlib import Path
from time import perf_counter
from math import comb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R63.run import np,episodes,LAWS,table,policies,choose,profile
from R61.run import disagreement
from R59.run import draw,learn

HAZARDS = (0,1/128,1/16,.5)


def source(seed,paths):
    h,k,y = draw(seed,32768)
    rate = (h-(2*y-1)*k).sum()/(2*h.sum())
    threshold = .5*(disagreement(h,k)+2*rate*(1-rate))
    ratio = np.zeros((9,17))
    for n in range(9):
        count = np.bincount((k[h==n]+n)//2,minlength=n+1)
        mass = (1+(count+count[::-1])/2)/(n+1+count.sum())
        b = np.array([comb(n,i)*rate**i*(1-rate)**(n-i) for i in range(n+1)])
        ratio[n,8+np.arange(-n,n+1,2)] = mass/((b+b[::-1])/2)
    return learn(h,k,y,paths),threshold,ratio


def filtering(likelihood,hazard=1/128):
    weight = np.empty_like(likelihood,dtype=float)
    p = .5
    for i,r in enumerate(likelihood.T):
        weight[:,i] = p
        post = p*r/(p*r+1-p)
        p = hazard+(1-2*hazard)*post
    assert np.isfinite(weight).all() and weight.min()>=0 and weight.max()<=1
    return weight


def histories(seed,hazard):
    rng = np.random.default_rng([seed,65])
    shape = (128,512)
    switches = rng.random(shape)<hazard
    switches[:,0] = rng.integers(2,size=shape[0])
    schedule = switches.cumsum(1)%2
    data = [episodes(rng,l,shape) for l in LAWS]
    h,k = [np.where(schedule,b,a) for a,b in zip(*data)]
    return schedule,h,k


def trial(seed,tab,paths):
    start = perf_counter()
    models,threshold,ratio = source(seed,paths)
    train_s = perf_counter()-start
    loss = np.array([profile(tab,paths,models,l) for l in LAWS])
    for hazard in HAZARDS:
        law,h,k = histories(seed,hazard)
        start = perf_counter()
        w = filtering(ratio[h,k+8])
        elapsed = perf_counter()-start
        rolling = np.array([1.,0.,.5])[choose(h,k,threshold,128)]
        a,b,c = loss[law].transpose(2,0,1)
        for name,v in [('soft',w),('threshold',(w>=.5).astype(float)),('rolling',rolling),
                       ('blend',.5),('learned',1.),('plugin',0.)]:
            value = v*a+(1-v)*b-v*(1-v)*(2*(a+b)-4*c)
            yield seed,hazard,name,value.mean(),np.mean(v),elapsed,train_s


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    paths = policies()['fixed8']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed hazard method risk weight filter_s train_s'.split())
        for s in range(6500,6532):
            out.writerows(trial(s,tab,paths))
