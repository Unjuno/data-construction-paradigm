import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import expit
from scipy.fft import next_fast_len,rfft,irfft
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R92.run import mechanisms,source,np


def integrate(truth,model,n,step):
    loc = np.rint(np.log(model[:,0]/model[:,1])/step).astype(int)
    risk = 0.
    for i in (0,1):
        p = np.bincount(loc-loc.min(),weights=truth[:,i])
        length = n*(len(p)-1)+1
        size = next_fast_len(length)
        dist = irfft(rfft(p,size)**n,size)[:length]
        assert abs(dist.sum()-1)<1e-10 and np.abs(dist[dist<0]).sum()<1e-10
        odds = (np.arange(length)+n*loc.min())*step
        risk += .5*.45**2*(dist@expit((2*i-1)*odds)**2)
    return risk


def trial():
    start = perf_counter()
    row = source()
    weight = row['target']/row['variance']
    old = np.genfromtxt(Path(__file__).parents[1]/'R92/shift.csv',delimiter=',',names=True)
    ref, = old[old['rho']==.25]
    for b in (2,4,8):
        n = 40//b
        ind,common = mechanisms(b,4)
        truth = .75*ind+.25*common
        for step in (.001,.00025):
            for name,model in [('frozen',ind),('supplied',truth)]:
                gap = weight*integrate(truth,model,n,step)
                factor = np.exp(n*step)
                if b==8:
                    assert gap/factor<=ref[name]<=gap*factor
                yield [b,n,40-n,320,step,name,gap,gap/factor,gap*factor,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('blocks worlds resets transitions step decoder gap lower upper cumulative_s'.split())
        out.writerows(trial())
