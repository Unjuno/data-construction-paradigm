import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R84.run import np,GRIDS,reference,lock,Common


def episodes(seed):
    rng = np.random.default_rng(seed)
    p = .5+rng.integers(-4,5,512)/64
    order = rng.integers(2,size=512)
    mixed = rng.binomial(2,p[:,None],size=(512,32))==1
    flip = rng.random(512)<GRIDS[-1].mean()
    reports = np.where(mixed,(order^flip)[:,None],-1)
    return order,reports


def fit(order,reports):
    zero = (reports==0).any(1)
    one = (reports==1).any(1)
    valid = zero^one
    n = valid.sum()
    mistakes = ((one!=order)&valid).sum()
    return n,mistakes,(mistakes+1)/(n+2)


def curve(r,opt,data,L=22):
    # On common flips every nonempty report set is unanimous.
    # For h>0 the excess over the supplied posterior is (estimate-error)^2.
    from R84.run import split
    B = L*L*r
    ev = Common(L,B,data,True)
    best = ev.assess(opt)[0]
    frozen = Common(L,B,data,False).assess(opt)[0]
    zero = ev.assess((0,0,0))[0]
    a,b,q = opt
    weight = penalty = 0.
    grid = GRIDS[-1]
    for d in sorted({a,b}):
        for h,_,scale in ev.parts[d]:
            if not h:
                continue
            profile = split(d,h,h,a).sum(0)
            prob = profile[q:].sum() if d==a else profile[:q].sum()
            weight += scale*prob
            x,y = (grid**h).mean(),((1-grid)**h).mean()
            penalty += scale*prob*(x/(x+y)-grid.mean())**2
    assert abs(best+penalty-frozen)<1e-12
    return zero,best,frozen,weight


if __name__=='__main__':
    start = perf_counter()
    policies = lock()
    mid = perf_counter()
    fits = []
    for s in range(8500,8564):
        order,reports = episodes(s)
        for n in (8,64,512):
            fits.append((s,n,*fit(order[:n],reports[:n])))
    end = perf_counter()
    data = reference(22)
    with open(Path(__file__).parents[1]/'R84/sensor.csv') as f:
        rows = list(csv.DictReader(f))
    curves = []
    for row in rows:
        r = int(row['ratio'])
        z,b,f,w = curve(r,policies[r],data)
        np.testing.assert_allclose([z,b,f],[float(row[k]) for k in ('zero','supplied','frozen')],atol=1e-12,rtol=0)
        curves.append((r,z,b,f,w))
    elapsed = perf_counter()-end
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed size valid mistakes estimate ratio zero supplied frozen weight target lock_s fit_s audit_s'.split())
        for fitrow in fits:
            for r,z,b,old,w in curves:
                risk = b+w*(fitrow[-1]-GRIDS[-1].mean())**2
                out.writerow([*fitrow,r,z,b,old,w,risk,mid-start,end-mid,elapsed])
