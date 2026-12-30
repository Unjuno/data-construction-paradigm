import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R231.run import np,ROOT,TRAIN,draw,laws,PERM
from R204.run import MAPS


def maps():
    old = np.genfromtxt(ROOT/'R229/finite.csv',delimiter=',',names=True).reshape(64,3,2)
    for i,row in enumerate(old[:,0,0]):
        yield 22500+i,np.eye(4)[draw(np.random.default_rng(22500+i),264)[int(row['idx'])]]
    yield -1,MAPS['bits']
    yield -2,MAPS['raw']


def marginal():
    p = np.average([laws(12,r).mean(0) for r in TRAIN],axis=0,weights=[1365,1366,1365])
    assert (p>0).all()
    np.testing.assert_allclose(p,p[PERM[-1]],atol=1e-14,rtol=0)
    np.testing.assert_allclose(p.sum(),1)
    return p


def trial():
    start = perf_counter()
    p = marginal()
    for seed,M in maps():
        R = M[PERM[-1]]
        joint = (M.T*p)@R
        np.testing.assert_allclose(joint.sum(),1)
        np.testing.assert_allclose(joint,joint.T,atol=1e-14,rtol=0)
        a,b = M.argmax(1),R.argmax(1)
        bad = np.argwhere((a[:,None]==a[None,:])&(b[:,None]!=b[None,:]))
        i,j = bad[0] if len(bad) else (-1,-1)
        err = (joint.sum(1)-joint.max(1)).sum()
        q = joint/joint.sum(1,keepdims=True)
        ix = joint>0
        entropy = -(joint[ix]*np.log2(q[ix])).sum()
        assert (err>0)==bool(len(bad))
        yield [seed,int(not len(bad)),err,entropy,i,j,*( [a[i],b[i],b[j]] if i>=0 else [-1]*3),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('menu exact error entropy i j symbol rev_i rev_j elapsed_s'.split())
        out.writerows(trial())
