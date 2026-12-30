import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R453.run import np,estimators


def distribution(q):
    h = 2**32
    z = (np.fft.fft(q)-1)*(2/h)
    a = .5*np.log1p(2*z.real+abs(z)**2)
    b = np.arctan2(z.imag,1+z.real)
    result = np.fft.ifft(np.exp(h*(a+1j*b))).real
    assert np.allclose(result.sum(-1),1) and result.min()>-1e-12
    return result


def check(q,y):
    m = np.stack([np.roll(q,i,axis=-1) for i in range(16)],axis=-2)
    a = np.eye(16)+(m-np.eye(16))*2**-31
    for _ in range(32):
        a = a@a
        a /= a.sum(-1,keepdims=True)
    assert np.allclose(a[...,0,:],y,atol=1e-12,rtol=0)


def sample(prefix,b):
    prior,events = [np.random.default_rng([prefix,16,b,i]) for i in range(2)]
    q = prior.dirichlet(np.ones(16),256)
    pair = np.stack([q,np.roll(q,8,axis=1)])
    u = events.random((256,128,5))
    x = (u[...,None]>q.cumsum(1)[:,None,None,:-1]).sum(-1)
    raw = np.stack([x,(x+8)%16])
    return pair,raw


def bit(raw,j):
    mass = (raw==j).mean((2,3))
    return np.where(np.arange(16)==j,mass[...,None],(1-mass[...,None])/15)


def trial():
    for b in range(16):
        pair,raw = sample(455,b)
        def obs(s):
            d = raw[...,s].sum(-1)%16
            return np.fft.fft(np.stack([(d==j).mean(-1) for j in range(16)],axis=-1))
        _,root = estimators(obs(slice(2)),obs(slice(2,5)))
        direct = np.stack([(raw==j).mean((2,3)) for j in range(16)],axis=-1)
        laws = np.stack([pair,np.full_like(pair,1/16),bit(raw,0),bit(raw,1),root,direct])
        y = distribution(laws)
        check(laws[:,:,0],y[:,:,0])
        err = abs(y[1:]-y[0]).mean(1)
        tv = abs(laws[1:]-pair).mean(1).sum(-1)/2
        for i in range(256):
            for j,e in enumerate(err[:,i]):
                yield b,i,j,e[0],e[1],e[1:].mean(),e.sum()/2,tv[j,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path arm zero one other endpoint active'.split())
        out.writerows(trial())
