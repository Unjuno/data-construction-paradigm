import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R452.run import np,roots,recover


def project(z):
    raw = np.fft.ifft(z).real
    ordered = np.sort(raw,axis=-1)[...,::-1]
    threshold = ((ordered.cumsum(-1)-1)/np.arange(1,raw.shape[-1]+1)).max(-1,keepdims=True)
    return np.maximum(raw-threshold,0)


def estimators(second,third):
    m = second.shape[-1]//2
    ridge = third*second.conj()/(abs(second)**2+.002)
    ridge[...,0] = 1
    z = np.ones_like(second)
    w = np.sqrt(second[...,1:m])
    z[...,1:m] = w*np.sign((w**3*third[...,1:m].conj()).real)
    z[...,m+1:] = z[...,1:m][...,::-1].conj()
    z[...,m] = np.sqrt(np.maximum(0,second[...,m].real))*np.sign(third[...,m].real)
    return project(ridge),project(z)


def endpoints(q):
    h = 2**32
    z = (np.fft.fft(q)-1)*(2/h)
    a = .5*np.log1p(2*z.real+abs(z)**2)
    b = np.arctan2(z.imag,1+z.real)
    return np.exp(h*(a+1j*b)).real.mean(-1)


def check(q,y):
    m = np.stack([np.roll(q,i,axis=-1) for i in range(q.shape[-1])],axis=-2)
    eye = np.eye(q.shape[-1])
    a = eye+(m-eye)*2**-31
    for _ in range(32):
        a = a@a
        a /= a.sum(-1,keepdims=True)
    assert np.allclose(a[...,0,0],y,rtol=0,atol=1e-12)


def trial():
    for size in (4,8,16):
        for b in range(8):
            prior,events = [np.random.default_rng([453,size,b,i]) for i in range(2)]
            q = prior.dirichlet([8,3,2]+[1/(size-3)]*(size-3),256)
            pair = np.stack([q,np.roll(q,size//2,axis=1)])
            z = np.fft.fft(pair)
            assert np.allclose(z[0]**2,z[1]**2)
            assert np.allclose(estimators(z**2,z**3)[1],pair,atol=1e-12,rtol=0)
            u = events.random((256,128,5))
            x = (u[...,None]>q.cumsum(1)[:,None,None,:-1]).sum(-1)
            raw = np.stack([x,(x+size//2)%size])
            def obs(s):
                d = raw[...,s].sum(-1)%size
                return np.fft.fft(np.stack([(d==j).mean(-1) for j in range(size)],axis=-1))
            args = obs(slice(2)),obs(slice(2,5))
            assert np.array_equal(args[0][0],args[0][1])
            ridge,root = estimators(*args)
            if size==4:
                assert np.allclose(ridge,recover(*args,.002)[0])
                assert np.allclose(root,roots(*args)[0])
            laws = np.stack([pair,ridge,root])
            y = endpoints(laws)
            check(laws[:,:,0],y[:,:,0])
            loss = abs(y[1:]-y[0]).mean(1)
            tv = abs(laws[1:]-pair).sum(-1).mean(1)/2
            for i in range(256):
                yield size,b,i,*loss[:,i],*tv[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('size batch path ridge root tvR tvRoot'.split())
        out.writerows(trial())
