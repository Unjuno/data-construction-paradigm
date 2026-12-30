import csv
import sys
from pathlib import Path
from time import perf_counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R74.run import RATIOS,reference,components,GRIDS
from R69.run import split,np,binom

FIXED = [(d,d,0) for d in range(33)]
SPARSE = [FIXED[d] for d in (0,1,2,4,8,16,24,32)]
MIXED = SPARSE+[(a,b,q) for a,b in ((1,4),(2,8),(2,16),(4,16),(8,24),(8,32))
                for q in range(1,a+1)]
assert len(set(MIXED))==len(MIXED)==len(FIXED)


@lru_cache(None)
def directional(h):
    grid = GRIDS[-1]
    a = binom.pmf(np.arange(h+1)[:,None],h,grid).mean(1)
    b = a[::-1]
    return (a+b)/2,a*b/(a+b)**2


@lru_cache(None)
def weights(d,early,h):
    w,v = directional(h)
    profile = np.stack([split(d,h,u,early).sum(0) for u in range(h+1)])
    return w@profile,(w*v)@profile


class Evaluator:
    def __init__(self,L,B,data):
        self.L,self.B,self.data = L,B,data
        self.parts,self.results = {},{}

    def distribution(self,d,early):
        if (d,early) not in self.results:
            if d not in self.parts:
                self.parts[d] = components(self.L,self.B,d,False,self.data)
            cost = np.zeros(early+1)
            mass = np.zeros_like(cost)
            p = self.data[0]
            probs = binom.pmf(np.arange(d+1)[:,None],d,2*p*(1-p)).mean(1)
            for h,base,scale in self.parts[d]:
                w,v = weights(d,early,h)
                cost += base*w+scale*v
                mass += probs[h]*w
            assert abs(mass.sum()-1)<1e-10
            self.results[d,early] = mass,cost
        return self.results[d,early]

    def assess(self,policy):
        a,b,q = policy
        if a==b:
            return self.distribution(a,0)[1][0],2*(self.B-a)
        mass,stop = self.distribution(a,a)
        check,more = self.distribution(b,a)
        np.testing.assert_allclose(mass,check,atol=1e-12,rtol=0)
        probes = a*mass[q:].sum()+b*mass[:q].sum()
        return stop[q:].sum()+more[:q].sum(),2*(self.B-probes)


def trial():
    lock = {}
    for L in (8,18):
        start = perf_counter()
        data = reference(L)
        setup = perf_counter()-start
        for r in RATIOS:
            B = r*L*L
            ev = Evaluator(L,B,data)
            for family,options in [('fixed',FIXED),('mixed',MIXED),('sparse',SPARSE),('zero',[FIXED[0]])]:
                key = r,family
                batch = options if L==8 else [lock[key]]
                start = perf_counter()
                results = [ev.assess(opt) for opt in batch]
                elapsed = perf_counter()-start
                if L==8:
                    lock[key] = batch[min(range(len(batch)),key=lambda i:results[i][0])]
                for opt,(risk,steps) in zip(batch,results):
                    yield L,r,B,family,*opt,int(opt==lock[key]),risk,steps,setup,elapsed


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L ratio reads family early late threshold selected risk transitions ref_s incremental_s'.split())
        out.writerows(trial())
