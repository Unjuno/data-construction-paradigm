import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R457.run import np,sample,normalize,distribution,tv


def counts(prefix,b,sparse):
    if sparse:
        prior,events = [np.random.default_rng([prefix,16,b,i]) for i in range(2)]
        q = prior.dirichlet([8,3,2]+[1/13]*13,256)
        pair = np.stack([q,np.roll(q,8,axis=1)])
        u = events.random((256,640))
        raw = (u[...,None]>q.cumsum(1)[:,None,:-1]).sum(-1)
        x = np.stack([raw,(raw+8)%16])
    else:
        pair,raw = sample(prefix,b)
        x = raw.reshape(2,256,640)
    c = (x.reshape(2,256,16,40)==np.arange(16)[:,None]).sum(-1)
    return pair,c


def adapt(c):
    s = (c*(c-1)).sum(-1)/(40*39)
    w = .25*np.clip((2/17-1/16)/np.maximum(s-1/16,1e-9),0,1)
    return s,w


def trial():
    for sparse in (0,1):
        for b in range(16):
            q,c = counts(45801+sparse,b,sparse)
            s,w = adapt(c)
            x = normalize(c/40)
            laws = np.stack([x,.75*x+.25/16,x+w[...,None]*(1/16-x)])
            assert np.allclose(laws.sum(-1),1)
            active = tv(laws,q)
            endpoint = tv(distribution(laws),distribution(q))
            for i in range(256):
                yield sparse,b,i,w[:,i].mean(),s[:,i].mean(),(q[0,i]**2).sum(),*active[:,i],*endpoint[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sparse batch path w s truth a0 af aa y0 yf ya'.split())
        out.writerows(trial())
