import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R51.run import world,counts,unresolved,known_risk,evaluate,np,SIZES


def first_hit(p,B,d):
    # First d-1 inspected pairs homogeneous, dth mixed, then B-2d endpoint reads.
    return np.pad(unresolved(p,B-2,d-1)*(2*p*(1-p)),((1,1),(0,0)))


def adaptive(L,B,cap):
    p,t = world(L)
    miss = unresolved(p,B,cap)
    total = miss.sum(0)
    expected = cap*total.mean()
    mse = known_risk(miss,t.mean(0,keepdims=True))+miss.sum(0)@((t[0]-t[1])**2)/36
    for d in range(1,cap+1):
        hit = first_hit(p,B,d)
        total += hit.sum(0)
        expected += d*hit.sum()/len(p)
        mse += known_risk(hit,t)
    return mse,expected,2*(B-expected),miss.sum()/len(p),abs(total-1).max()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['L','adaptive','probes','transitions','unresolved','residual']+
                     [f'fixed{r}' for r in range(9)])
        for L in SIZES:
            B = 8*L**2
            fixed = [evaluate(L,B,r)[0] for r in range(9)]
            assert abs(adaptive(L,B,1)[0]-fixed[1])<1e-10
            out.writerow([L,*adaptive(L,B,8),*fixed])
