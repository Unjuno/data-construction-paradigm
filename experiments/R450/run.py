import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R438.run import np,evolve,verify


def cyclic(q):
    return np.stack([np.roll(q,i,axis=-1) for i in range(4)],axis=-2)


def trial():
    for b in range(16):
        prior,events = [np.random.default_rng([450,b,i]) for i in range(2)]
        q = prior.dirichlet([8,3,2,1],256)
        pair = np.stack([q,np.roll(q,2,axis=1)])
        active = cyclic(pair)
        truth = evolve(active)
        for j in range(2):
            verify(active[j,0],truth[j,0])
        for n in (1,2,3,4,8):
            m = np.linalg.matrix_power(active,n)
            assert np.allclose(m[1],np.roll(m[0],2*(n%2),axis=-1),rtol=0,atol=1e-13)
        u = events.random((256,128))
        jumps = (u[:,:,None]>q.cumsum(1)[:,None,:3]).sum(2)
        raw = np.stack([jumps,(jumps+2)%4])
        even = raw.reshape(2,256,64,2).sum(-1)%4
        assert np.array_equal(even[0],even[1])
        # The first 60 double probes have likelihood ratio one.
        counts = np.eye(4)[raw[:,:,120:]].sum(2)
        ll = (counts*np.log(pair[1]/pair[0])).sum(-1)
        y = truth[:,:,0,0]
        mid = y.mean(0)
        pred = np.where(ll>0,y[1],np.where(ll<0,y[0],mid))
        loss = abs(pred-y).mean(0)
        for i in range(256):
            yield b,i,*q[i],*y[:,i],*m[:,i,0,0],*ll[:,i],loss[i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path q0 q1 q2 q3 y0 y1 even0 even1 ll0 ll1 mixed'.split())
        out.writerows(trial())
