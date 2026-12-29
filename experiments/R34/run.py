import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R32.run import observations,np,world,small,joint,loss,decoder


def phases(e,n=1024):
    p,_ = world(n)
    q = 2*p*(1-p)
    a,b = np.r_[q,e*q],np.r_[q,q]
    m,l = 32*n//2,32*n//3
    return np.hstack((joint(small(a,m),small(b,l)),joint(small(b,m),small(a,l))))


def partitions():
    return ((np.arange(1,32768)[:,None] << 1) >> np.arange(16) & 1).astype(float)


def select(mass):
    masks = partitions()
    cond = masks@mass
    p = cond.mean(1)
    both = (cond*cond).mean(1)
    cross = p-both
    score = (both*np.log2(both/p**2)+2*cross*np.log2(cross/(p*(1-p)))+
             (1-2*p+both)*np.log2((1-2*p+both)/(1-p)**2))
    return masks,score,score.argmax()


def risks(masks,mass,t):
    p = masks@mass
    mean = p.mean(1)
    cov = (p@(t-t.mean()))/len(t)
    return t.var()-cov**2/(mean*(1-mean))


def trial(e):
    mass = phases(e)
    start = perf_counter()
    masks,score,best = select(mass)
    cost = perf_counter()-start
    mixed,t = observations(e)
    np.testing.assert_allclose((mass[:,:16]+mass[:,16:])/2,mixed,atol=1e-12)
    values = risks(masks,mixed,t)
    flag = (np.indices((4,4))>0).all(0).ravel()
    hand, = np.flatnonzero((masks==flag).all(1))
    for name,i in [('selected',best),('flag',hand),('oracle',values.argmin())]:
        v = np.stack((1-masks[i],masks[i]))
        a = v@mass
        joint_prob = a@a.T/32
        p = joint_prob.sum(0)
        direct = np.sum(joint_prob*np.log2(joint_prob/np.outer(p,p)))
        assert abs(direct-score[i])<1e-12
        out = v@mixed
        assert abs(loss(out,t,decoder(out,t))-values[i])<1e-12
        yield e,name,int(2*(i+1)),''.join(map(str,masks[i].astype(int))),score[i],values[i],cost
    yield e,'uniform','','',score.mean(),values.mean(),cost


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('e method mask membership mi risk search_s'.split())
        for e in (0,.1,.5,1):
            out.writerows(trial(e))
