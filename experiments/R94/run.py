import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.stats import betabinom,binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R93.run import mechanisms,integrate,source,np

E = np.array([.05,.5])


def signs(h):
    u = np.arange(h+1)[:,None]
    prob = betabinom.pmf(u,h,3*E,3*(1-E))
    return .5*(prob+prob[::-1])


def beta_law(b):
    p = .5+np.arange(-4,5)/64
    q = 1-(p*p+(1-p)**2)**4
    rows = []
    for h in range(b+1):
        mass = binom.pmf(h,b,q).mean()
        for u,prob in enumerate(signs(h)[:h//2+1]):
            rows.append(mass*prob*(1 if 2*u==h else 2))
    result = np.array(rows)
    np.testing.assert_allclose(result.sum(0),1,rtol=0,atol=1e-12)
    return result


def trial():
    start = perf_counter()
    row = source()
    weight = row['target']/row['variance']
    for b in (2,4,8):
        n = 40//b
        ind,common = mechanisms(b,4)
        old = .75*ind+.25*common
        truth = beta_law(b)
        tv = abs(old-truth).sum(0)/2
        for step in (.001,.00025):
            for name,model in [('transfer',old),('supplied',truth)]:
                gap = weight*integrate(truth,model,n,step)
                factor = np.exp(n*step)
                yield [b,n,40-n,320,step,name,gap,gap/factor,gap*factor,*tv,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('blocks worlds resets transitions step decoder gap lower upper tv_low tv_high cumulative_s'.split())
        out.writerows(trial())
