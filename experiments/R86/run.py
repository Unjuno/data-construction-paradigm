from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R84.run import np,GRIDS,Evaluator,lock,reference,split
from R85.run import curve


def false_common(d,grid):
    p = .5+np.arange(-4,5)[:,None]/64
    m = 2*p*(1-p)
    # Probability of no positive OR no negative report.
    return ((1-m*grid)**d+(1-m*(1-grid))**d-(1-m)**d).mean()


def familiar_penalty(ev,opt):
    a,b,q = opt
    extra = 0.
    grid = GRIDS[-1]
    for d in sorted({a,b}):
        for h,_,scale in ev.parts[d]:
            if not h:
                continue
            profile = split(d,h,h,a).sum(0)
            prob = profile[q:].sum() if d==a else profile[:q].sum()
            x,y = (grid**h).mean(),((1-grid)**h).mean()
            extra += scale*prob*(x+y)*(x/(x+y)-grid.mean())**2
    return extra


def trial():
    start = perf_counter()
    policies = lock()
    mid = perf_counter()
    data = reference(22)
    with open(Path(__file__).parents[1]/'R84/sensor.csv') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        r = int(row['ratio'])
        opt = policies[r]
        ev = Evaluator(22,484*r,data)
        familiar = ev.assess(opt)[0]
        cost = familiar_penalty(ev,opt)
        zero,best,frozen,_ = curve(r,opt,data)
        np.testing.assert_allclose([familiar,zero,best,frozen],
            [float(row[k]) for k in ('familiar','zero','supplied','frozen')],rtol=0,atol=1e-12)
        for d in (2,4,8,16,32):
            chance = false_common(d,GRIDS[-1])
            yield [r,d,chance,familiar,best,cost,frozen-best,.5*chance*cost,
                   mid-start,perf_counter()-mid]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('ratio pairs false_common familiar supplied always_common_loss always_familiar_loss regret lock_s cumulative_s'.split())
        out.writerows(trial())
