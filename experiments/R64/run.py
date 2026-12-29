from pathlib import Path
import sys
import csv
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R63.run import np,train,table,policies,episodes,LAWS,choose,profile

PERIODS = (512,256,128,64,32)


def sample(seed,prefix=64):
    rng = np.random.default_rng([seed,prefix])
    return [episodes(rng,l,(128,512)) for l in LAWS]


def mix(data,schedule):
    return [np.where(schedule,b,a) for a,b in zip(*data)]


def trial(seed,tab,paths):
    models,threshold = train(seed,paths)
    data = sample(seed)
    loss = np.array([profile(tab,paths,models,l) for l in LAWS])
    time = np.arange(512)
    for period in PERIODS:
        for start in (0,1):
            law = (start+time//period)%2
            h,k = mix(data,law)
            for width in (128,512):
                begin = perf_counter()
                decision = choose(h,k,threshold,width)
                elapsed = perf_counter()-begin
                if period==512:
                    for j in (129,318,511):
                        idx = slice(max(0,j-width),j)
                        x,y = h[:,idx],k[:,idx]
                        den = (x*(x-1)//2).sum(1)
                        num = ((x*x-y*y)//4).sum(1)
                        np.testing.assert_array_equal(decision[:,j],np.where(den==0,2,num>=threshold*den))
                risk = loss[law,decision]
                for half in (0,1):
                    idx = time%128//64==half
                    ref = loss[law[idx]]
                    yield (seed,period,start,width,half,risk[:,idx].mean(),*ref.mean(0),
                           ref[:,:2].min(1).mean(),elapsed)


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    paths = policies()['fixed8']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed period start width half selected learned plugin blend oracle decision_s'.split())
        for seed in range(6400,6432):
            out.writerows(trial(seed,tab,paths))
