import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R43.run import np,targets,BUDGET,expected
from R39.run import mass_for
from R38.run import loss,decoder,calibrate


def simulate(mass,t,n,r,seed):
    rng = np.random.default_rng(seed)
    cdf = mass.cumsum(0)
    cdf[-1] = 1
    vals = []
    for _ in range(1024):
        ids = rng.integers(32,size=n)
        code = (rng.random(n)>=cdf[:,ids]).sum(0)
        y = rng.binomial(r,t[ids])/r
        vals.append(loss(mass,t,calibrate(code,y,16))/t.var())
    return np.mean(vals),np.std(vals,ddof=1)/32


def trial(d):
    m,l = 32768//(2*d),32768//(3*d)
    cost = 2*m+3*l
    mass = mass_for(m,l)
    t = targets()['terminal']
    intrinsic = loss(mass,t,decoder(mass,t))/t.var()
    residual = abs(mass.sum(0)-1).max()
    for r in range(1,129):
        n = BUDGET//(cost+1024*r)
        total = expected(mass,t,n,r)
        clean = expected(mass,t,n,np.inf)
        assert total>=clean>=intrinsic-1e-12
        check = ('','')
        if d==64 and r in (1,16):
            check = simulate(mass,t,n,r,4400+int(r==16))
        yield d,cost,r,n,n*(cost+1024*r),intrinsic,clean-intrinsic,total-clean,total,residual,*check


if __name__=='__main__':
    start = perf_counter()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('d sensor r worlds total intrinsic estimation noise risk residual mc se'.split())
        for d in (1,2,4,8,16,32,64):
            out.writerows(trial(d))
    print('elapsed including MC and CSV',perf_counter()-start)
