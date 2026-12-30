import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R458.run import np,counts,normalize,adapt,distribution


def joint(q,level):
    h = 2**level
    f = np.fft.fft(q)
    z = (np.stack([f,-f])-1)*(2/h)
    a = .5*np.log1p(2*z.real+abs(z)**2)
    b = np.arctan2(z.imag,1+z.real)
    total,signed = np.fft.ifft(np.exp(h*(a+1j*b))).real
    masses = np.stack([total+signed,total-signed],axis=-2)/2
    parity = np.exp(h*np.log1p(-4/h))
    assert np.allclose(masses.sum(-1),[(1+parity)/2,(1-parity)/2],rtol=0,atol=1e-12)
    assert masses.min()>-1e-12
    return masses


def direct(q):
    m = np.stack([np.roll(q,i) for i in range(16)])
    v = np.zeros((2,16))
    v[0,0] = 1
    for _ in range(256):
        v = (127*v+v[::-1]@m)/128
    assert np.allclose(v,joint(q,8),rtol=0,atol=1e-12)


def trial():
    for b in range(16):
        pair,c = counts(460,b,True)
        x = normalize(c[0]/40)
        w = adapt(c[0])[1]
        fit = x+w[:,None]*(1/16-x)
        laws = np.stack([pair,np.stack([fit,np.roll(fit,8,axis=1)])])
        direct(pair[0,0])
        y = joint(laws,32)
        assert np.allclose(y.sum(-2),distribution(laws),rtol=0,atol=1e-12)
        for k in (0,1):
            assert np.allclose(y[:,1,:,k],np.roll(y[:,0,:,k],8*k,axis=-1),rtol=0,atol=1e-12)
        err = y[1]-y[0]
        resolved = abs(err).sum((-1,-2))/2
        marginal = abs(err.sum(-2)).sum(-1)/2
        assert np.all(resolved>=marginal-1e-12)
        for i in range(256):
            yield b,i,*resolved[:,i],*marginal[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path joint0 joint1 marginal0 marginal1'.split())
        out.writerows(trial())
