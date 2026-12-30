import sys
from pathlib import Path
from time import perf_counter
import csv
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R123.run import np,states,MASKS,equality,evaluate,risk,choose


def frontier(L,budget,counts,partner=95):
    p,y = states(L)
    rows = []
    for n in counts:
        a = evaluate(p@MASKS[equality()],budget-n,y)[0]
        b = evaluate(p@MASKS[partner-1],n,y)[0]
        joint = (a[:,:,None]*b[:,None,:]).reshape(len(y),-1)
        np.testing.assert_allclose(joint.sum(1),1,atol=1e-12,rtol=0)
        r = risk(joint,y)
        rows.append([r[:2].mean(),*r[2:]])
    return np.array(rows)


def trial():
    locked = {}
    for budget,step in [(64,1),(256,8)]:
        clock = perf_counter()
        counts = np.arange(0,budget+1,step)
        src = frontier(8,budget,counts)
        locked[budget] = counts,src,choose(src[:,0]),perf_counter()-clock
    old = np.genfromtxt(root/'R122/masks.csv',delimiter=',',names=True)
    ref = np.genfromtxt(root/'R123/partners.csv',delimiter=',',names=True)
    for budget,(counts,src,j,elapsed) in locked.items():
        clock = perf_counter()
        target = frontier(32,budget,counts)
        single = old[old['n']==budget]['hit']
        np.testing.assert_allclose(target[[0,-1],0],single[[237,94]],atol=1e-12,rtol=0)
        if budget==64:
            assert abs(target[32,0]-ref['target'][94])<1e-12
        oracle = choose(target[:,0])
        audit = perf_counter()-clock
        for i,n in enumerate(counts):
            yield [budget,n,int(i==j),int(i==oracle),*src[i],*target[i],single.min(),elapsed,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('budget partner selected oracle source source_drift source_law target drift law single search_s audit_s'.split())
        out.writerows(trial())
