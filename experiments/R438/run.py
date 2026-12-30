import sys
import csv
import numpy as np
import mpmath as mp

I = np.eye(4)
SHIFTS = np.stack([np.roll(I,j,axis=1) for j in range(3)])


def matrix(freq):
    return np.einsum('...ij,jik->...ik',freq,SHIFTS)


def evolve(active,level=32):
    a = I+(active-I)*2**(1-level)
    for _ in range(level):
        a = a@a
        a /= a.sum(-1,keepdims=True)
    return a


def verify(active,result):
    with mp.workdps(50):
        m = mp.eye(4)+(mp.matrix(active.tolist())-mp.eye(4))*mp.mpf(2)**-31
        assert abs(float((m**(2**32))[0,0])-result[0,0])<1e-12
    v = I.copy()
    for _ in range(256):
        v = v@(I+(active-I)/128)
    assert np.allclose(v,evolve(active,8),rtol=0,atol=1e-12)


def trial():
    for b in range(16):
        rate,change,jump = [np.random.default_rng([438,b,i]) for i in range(3)]
        r = rate.uniform(.4,.8,(256,1))
        p = np.tile([.15,.85],2)
        freq = np.stack([np.broadcast_to(1-r,(256,4)),r*(1-p),r*p],axis=-1)
        active = matrix(np.stack([freq,np.roll(freq,1,axis=1)]))
        exact = evolve(active)
        for k in (0,1):
            verify(active[k,0],exact[k,0])
        traces = np.trace(exact,axis1=-2,axis2=-1)
        assert np.allclose(traces[0],traces[1],rtol=0,atol=1e-12)
        y = exact[:,:,0,0]
        d = (change.random((256,4,256))<r[:,:,None])*(1+(jump.random((256,4,256))<p[:,None]))
        for n in (16,64,256):
            counts = np.stack([(d[:,:,:n]==j).sum(-1) for j in range(3)],axis=-1)
            pair = np.stack([counts,np.roll(counts,1,axis=1)])
            total = pair.sum(2)
            assert np.array_equal(total[0],total[1])
            row = evolve(matrix(pair/n))[:,:,0,0]
            pooled = evolve(matrix(np.repeat(pair.mean(2,keepdims=True),4,axis=2)/n))[:,:,0,0]
            for i in range(256):
                yield b,i,n,r[i,0],*y[:,i],*row[:,i],pooled[0,i],traces[0,i]/4


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path n rate y0 y1 row0 row1 pooled trace_mean'.split())
        out.writerows(trial())
