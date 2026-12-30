import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R58.run import np,ERRORS,table,policies,decoders,score,posterior


def draw(seed,size):
    rng = np.random.default_rng(seed)
    p = .5+rng.integers(-4,5,size)/32
    order = rng.integers(2,size=size)
    e = rng.choice(ERRORS,size=size)
    h = rng.binomial(8,2*p*(1-p))
    ups = rng.binomial(h,np.where(order==1,1-e,e))
    return h,2*ups-h,order


def learn(h,k,y,paths):
    def frequencies(index,bins):
        return (1+np.bincount(index,weights=y,minlength=bins))/(2+np.bincount(index,minlength=bins))
    full = frequencies(17*h+k+8,153)
    lead = frequencies(k+8,17)
    error = (h-(2*y-1)*k).sum()/(2*h.sum())
    return dict(learned={key:full[17*key[1]+key[2]+8] for key in paths},
                lead={key:lead[key[2]+8] for key in paths},
                plugin={key:posterior(key[2],error) for key in paths})


def trial():
    paths = policies()['fixed8']
    locked = []
    for seed in range(5900,5932):
        start = perf_counter()
        data = draw(seed,32768)
        split = perf_counter()
        models = learn(*data,paths)
        locked.append((seed,models,split-start,perf_counter()-split))
    tab = dict(table(32,8192,8))
    controls = decoders(tab,paths)
    for seed,models,gen,fit in locked:
        for name,q in {**controls,**models}.items():
            for e in ERRORS:
                yield seed,name,e,score(tab,paths,e,q),gen,fit


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method e risk generate_s fit_s'.split())
        out.writerows(trial())
