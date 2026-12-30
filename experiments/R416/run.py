import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R415.run import np,endpoint

E = np.eye(4)
J,K = (np.roll(E,d,1) for d in (1,2))


def truth(p):
    active = .25*E+.75*((1-p)*J+p*K)
    r = np.array([1,1j,-1,-1j])
    for level in (8,32):
        h = 2**level
        z = 1.5/h*((1-p)*r+p*r*r-1)
        a = .5*np.log1p(2*z.real+abs(z)**2)
        b = np.arctan2(z.imag,1+z.real)
        y = np.exp(h*(a+1j*b)).real.mean()
        assert abs(y-endpoint(active,level))<1e-12
        if level==8:
            v = E[0]
            for _ in range(h):
                v = v@((1-2/h)*E+2/h*active)
            assert abs(v[0]-y)<1e-12
    return y


def batch(active):
    a = E+(active-E)*2**-31
    for _ in range(32):
        a = a@a
        a /= a.sum(-1,keepdims=True)
    assert abs(a[0,0,0]-endpoint(active[0],32))<1e-12
    return a[:,0,0]


def trial():
    seeds = range(416000,416512)
    change,jump = np.stack([np.random.default_rng(s).random((2,4,64)) for s in seeds],axis=1)
    for c in (.05,.15,.30,.45):
        pair = [.5-c,.5+c]
        ys = list(map(truth,pair))
        for n in (4,16,64):
            for p,y in zip(pair,ys):
                d = (change[:,:,:n]<.75)*(1+(jump[:,:,:n]<p))
                f = E[d].mean(2)
                assert np.array_equal(d!=0,change[:,:,:n]<.75)
                estimates = []
                for freq in (f,f.mean(1,keepdims=True)):
                    active = sum(freq[:,:,k,None]*mat for k,mat in enumerate((E,J,K)))
                    estimates.append(batch(active))
                for seed,raw,pool in zip(seeds,*estimates):
                    yield seed,c,n,p,y,np.mean(ys),raw,pool


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed contrast n p truth binary raw pool'.split())
        out.writerows(trial())
