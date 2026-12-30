import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R326.run import np,plan,infer,choose,observe,score,GAPS,SHIFTS,GRID
from R319.run import SITES,N

H = np.arange(2,25)
START = np.arange(-45,40)
WEIGHT = .2/(N-8)
GOOD = np.arange(8)-GRID[:,None]-START[0]


def likelihood(obs,r=.005):
    # Divide out the independent all-background probability for each row.
    ratio = np.where(obs,(15+r)/(16*r),1/16)
    padded = np.pad(ratio,((0,0),(25,25)),constant_values=1)
    pairs = padded[:,:-1]*padded[:,1:]
    s = START-START[0]
    active = pairs[:,None,s]*pairs[:,s+H[:,None]]
    mixed = (active+padded[:,None,s])/2
    base = WEIGHT*(N-len(s)+mixed.sum(2))
    prefix = np.pad(mixed.cumsum(2),((0,0),(0,0),(1,0)))
    sums = prefix[:,:,GOOD[:,-1]+1]-prefix[:,:,GOOD[:,0]]
    return np.log(base[:,:,None]+(.1-WEIGHT)*sums).sum(0)


def check(obs,logp,r=.005):
    for h,d in ((2,-8),(12,4),(24,16)):
        w = np.where((np.arange(N)+d)%N<8,.1,WEIGHT)
        value = np.zeros(len(obs))
        for sites in ((0,),(0,1,h,h+1)):
            ratio = np.ones((len(obs),N))
            for j in sites:
                ratio[:,(SITES-j)%N] *= np.where(obs,(15+r)/(16*r),1/16)
            value += (ratio@w)/2
        np.testing.assert_allclose(logp[h-2,d+8],np.log(value).sum(),rtol=0,atol=1e-7)


def trial():
    for seed in range(327000,327064):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                obs = observe(seed,g,d)[0][:16]
                obs |= np.random.default_rng([327,seed,g,int(d)+10]).random(obs.shape)<.005
                start = perf_counter()
                z,base,_,_,h,c = plan(obs)
                common = perf_counter()-start
                start = perf_counter()
                b = infer(obs,h,-round(c-3.5))[1] if h>=0 else 0
                robust = choose(z,h,b) if h>=0 else z[base]
                filt = perf_counter()-start
                start = perf_counter()
                lp = likelihood(obs)
                i,j = np.unravel_index(lp.argmax(),lp.shape)
                joint = choose(z,H[i],GRID[j])
                cost = perf_counter()-start
                if seed==327000 and d==4:
                    check(obs,lp)
                vals = [score(row,sites,d) for row in (robust,joint,choose(z,g,d))]
                yield [seed,g,d,h,b,H[i],GRID[j],*vals,common,filt,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift h b inferred anchor filtered joint known shared_s filter_s joint_s'.split())
        out.writerows(trial())
