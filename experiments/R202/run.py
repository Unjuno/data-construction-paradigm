import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R201.run import np,ordered,A,B,MAP
from R147.run import PERM


def distributions(p,rho,m,gaps):
    x = np.stack([ordered(p,rho,[pair],m) for pair in gaps])
    joint = x.T@x/len(x)
    mu = x.mean(0)
    np.testing.assert_allclose(joint.sum(0),mu,atol=1e-12)
    scrambled = np.mean([joint[np.ix_(v,v)] for v in PERM],axis=0)
    return joint,MAP.T@joint@MAP,scrambled,np.outer(mu,mu)


def trial():
    start = perf_counter()
    for rho in (.45,.75):
        diffs = []
        for k in range(-4,5):
            for m in (0,1):
                a,b = [distributions(.5+k/256,rho,m,g) for g in (A,B)]
                diff = [x-y for x,y in zip(a,b)]
                diffs.append(diff)
                yield [rho,k,m,*[abs(x).sum()/2 for x in diff],perf_counter()-start]
        yield [rho,0,-1,*[abs(np.mean(x,axis=0)).sum()/2 for x in zip(*diffs)],perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho drift law ordered sorted permuted independent elapsed_s'.split())
        out.writerows(trial())
