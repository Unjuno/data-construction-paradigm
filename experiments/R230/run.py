import sys
import csv
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R229.run import np,ROOT,TEST,TRAIN,draw,laws,counts,train,features,signed


def distribution(p,c,m):
    prob = np.exp(c@np.log(p).T+m[:,None])
    np.testing.assert_allclose(prob.sum(0),1,atol=1e-10,rtol=0)
    return prob.reshape(len(c),2,54).mean(2)/2


def solve(f,joint,penalty=.001):
    mass = joint.sum(1)
    rhs = f.T@(joint[:,1]-joint[:,0])
    gram = (f.T*mass)@f+penalty*np.eye(f.shape[1])
    w = np.linalg.solve(gram,rhs)
    np.testing.assert_allclose(gram@w,rhs,atol=1e-12,rtol=0)
    return w


def source_loss(scores,joint):
    return joint[:,0]@(scores+1)**2+joint[:,1]@(scores-1)**2


def trial():
    old = np.genfromtxt(ROOT/'R229/finite.csv',delimiter=',',names=True).reshape(64,3,2)
    c,m = counts(32)
    src = {r:laws(12,r) for r in TRAIN}
    targets = {r:laws(32,r) for r in TEST}
    for i in range(64):
        seed = 22900+i
        idx = int(old['idx'][i,0,0])
        M = np.eye(4)[draw(np.random.default_rng(22500+i),264)[idx]]
        start = perf_counter()
        w,b,heads,_ = train(seed,src,M)
        f = features(c,np.eye(4),w,b)
        finite = np.stack([f@h[0][:,0] for h in heads])
        replay = perf_counter()-start
        start = perf_counter()
        distributions = [distribution(src[r]@M,c,m) for r in TRAIN]
        mixes = [distributions[1],np.average(distributions,axis=0,weights=[1365,1366,1365])]
        scores = np.stack([f@solve(f,joint) for joint in mixes])
        fit = perf_counter()-start
        for j,rho in enumerate(TEST):
            start = perf_counter()
            delta = signed(targets[rho]@M,c,m)
            acc = .5+np.where(finite>0,-1,1)@delta/2
            np.testing.assert_allclose(acc,old['accuracy'][i,j],atol=1e-12,rtol=0)
            pop = .5+np.where(scores>0,-1,1)@delta/2
            audit = perf_counter()-start
            for k,J in enumerate(mixes):
                exact = .5+np.sign(J[:,0]-J[:,1])@delta/2
                yield [seed,rho,k,idx,acc[k],pop[k],exact,source_loss(finite[k],J),
                       source_loss(scores[k],J),replay,fit,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho mixed idx finite population exact finite_loss pop_loss replay_s fit_s audit_s'.split())
        out.writerows(trial())
