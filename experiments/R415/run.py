import sys
import csv
import numpy as np


def endpoint(active,level):
    p = 4/(2**(level+1))
    a = (1-p)*np.eye(4)+p*active
    for _ in range(level):
        a = a@a
        a /= a.sum(1,keepdims=True)
    return a[0,0]


def reference(step,level):
    # Fourier filter for net displacement zero modulo four.
    roots = np.array([1,1j,-1,-1j])
    z = 1.5/2**level*(roots**step-1)
    logmod = .5*np.log1p(2*z.real+abs(z)**2)
    phase = np.arctan2(z.imag,1+z.real)
    return np.exp(2**level*(logmod+1j*phase)).real.mean()


def trial():
    eye = np.eye(4)
    for seed in range(415000,415256):
        coins = np.random.default_rng(seed).random((4,64))<.75
        for n in (4,16,64):
            rates = coins[:,:n].mean(1)[:,None]
            for level in (8,16,32):
                truth = [reference(d,level) for d in (1,2)]
                reset = endpoint(np.full((4,4),.25),level)
                for d,y in enumerate(truth,1):
                    shift = np.roll(eye,d,axis=1)
                    active = .25*eye+.75*shift
                    assert abs(endpoint(active,level)-y)<1e-12
                    if level==8 and seed==415000:
                        v = eye[0]
                        for _ in range(256):
                            v = v@((1-2/256)*eye+2/256*active)
                        assert abs(v[0]-y)<1e-12
                    observed = (np.arange(4)[:,None]+d*coins[:,:n])%4
                    assert np.array_equal(observed!=np.arange(4)[:,None],coins[:,:n])
                    empirical = eye[observed].mean(1)
                    assert np.array_equal(empirical,(1-rates)*eye+rates*shift)
                    yield seed,n,level,d,y,np.mean(truth),reset,endpoint(empirical,level)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n level step truth binary reset learned'.split())
        out.writerows(trial())
