import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R122.run import np,states,MASKS,equality,evaluate,risk


def grid(L,n=32):
    p,y = states(L)
    base,_ = evaluate(p@MASKS[equality()],64-n,y)
    results = []
    for i,m in enumerate(MASKS):
        second,_ = evaluate(p@m,n,y)
        joint = (base[:,:,None]*second[:,None,:]).reshape(len(y),-1)
        np.testing.assert_allclose(joint.sum(1),1,atol=1e-12,rtol=0)
        paired = risk(joint,y)
        _,single = evaluate(p@m,64,y)
        if i==equality():
            np.testing.assert_allclose(paired,single,atol=1e-12,rtol=0)
        results.append([paired[:2].mean(),*paired[2:],single[:2].mean()])
    return np.array(results)


def choose(scores):
    return np.flatnonzero(scores<=scores.min()+1e-12)[0]


if __name__=='__main__':
    start = perf_counter()
    source = grid(8)
    j = choose(source[:,0])
    mid = perf_counter()
    target = grid(32)
    elapsed = perf_counter()-mid
    old = np.genfromtxt(Path(__file__).parents[1]/'R122/masks.csv',delimiter=',',names=True)
    np.testing.assert_allclose(target[:,3],old['hit'][old['n']==64],atol=1e-12,rtol=0)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('id chosen source source_drift source_law source_single target drift law single search_s audit_s'.split())
        for i in range(255):
            out.writerow([i+1,int(i==j),*source[i],*target[i],mid-start,elapsed])
