import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R75.run import np,binom,MIXED,Evaluator,GRIDS,reference,RATIOS,split
from R53.run import components


class Common(Evaluator):
    def __init__(self,L,B,data,known):
        super().__init__(L,B,data)
        self.known = known

    def distribution(self,d,early):
        if (d,early) in self.results:
            return self.results[d,early]
        grid = GRIDS[-1]
        p = self.data[0]
        mass = np.zeros(early+1)
        cost = np.zeros_like(mass)
        if d not in self.parts:
            self.parts[d] = components(self.L,self.B,d,False,self.data)
        for h,base,scale in self.parts[d]:
            # All informative reports agree, so only their number matters.
            w = split(d,h,h,early).sum(0)
            error = grid.mean() if h else .5
            wrong = (grid**h).mean()
            decoder = error if self.known else wrong/(wrong+((1-grid)**h).mean())
            order_mse = error*(1-error)+(decoder-error)**2
            mass += w*binom.pmf(h,d,2*p*(1-p)).mean()
            cost += w*(base+scale*order_mse)
        assert abs(mass.sum()-1)<1e-10
        self.results[d,early] = mass,cost
        return mass,cost


def lock():
    with open(Path(__file__).parents[1]/'R75/policies.csv') as f:
        old = {(int(r['ratio']),tuple(int(r[k]) for k in ('early','late','threshold'))):float(r['risk'])
               for r in csv.DictReader(f) if r['L']=='8' and r['family']=='mixed'}
    data = reference(8)
    policies = {}
    for r in RATIOS:
        ev = Evaluator(8,64*r,data)
        risks = {o:ev.assess(o)[0] for o in MIXED}
        assert max(abs(v-old[r,o]) for o,v in risks.items())<1e-9
        policies[r] = min(risks,key=risks.get)
    return policies


def trial():
    start = perf_counter()
    policies = lock()
    mid = perf_counter()
    data = reference(22)
    end = perf_counter()
    for r,opt in policies.items():
        clock = perf_counter()
        args = 22,484*r,data
        familiar = Evaluator(*args)
        frozen = Common(*args,False)
        supplied = Common(*args,True)
        for ev in (frozen,supplied):
            for d in (0,1):
                np.testing.assert_allclose(ev.assess((d,d,0)),familiar.assess((d,d,0)),atol=1e-12,rtol=0)
        risk,steps = frozen.assess(opt)
        known,count = supplied.assess(opt)
        assert steps==count and risk>=known-1e-12
        yield [r,*opt,familiar.assess((0,0,0))[0],*familiar.assess(opt),risk,known,steps,
               mid-start,end-mid,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('ratio early late threshold zero familiar familiar_steps frozen supplied steps selection_s setup_s eval_s'.split())
        out.writerows(trial())
