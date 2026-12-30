import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R450.run import np,cyclic,evolve


def recover(second,third,ridge):
    den = abs(second)**2+ridge
    z = np.divide(third*second.conj(),den,out=np.zeros_like(second),where=den>0)
    z[...,0] = 1
    raw = np.fft.ifft(z,axis=-1).real
    ordered = np.sort(raw,axis=-1)[...,::-1]
    threshold = ((ordered.cumsum(-1)-1)/np.arange(1,5)).max(-1,keepdims=True)
    result = np.maximum(raw-threshold,0)
    assert np.allclose(result.sum(-1),1)
    return result,(raw.min(-1)<-1e-12)


def hist(x):
    return np.stack([(x==j).mean(-1) for j in range(4)],axis=-1)


def observations(prefix,b,n):
    prior,events = [np.random.default_rng([prefix,b,i]) for i in range(2)]
    q = prior.dirichlet([8,3,2,1],256)
    pair = np.stack([q,np.roll(q,2,axis=1)])
    u = events.random((256,n,5))
    x = (u[...,None]>q.cumsum(1)[:,None,None,:3]).sum(-1)
    return pair,np.stack([x,(x+2)%4])


def trial():
    for b in range(16):
        pair,x = observations(451,b,512)
        z = np.fft.fft(pair)
        assert np.allclose(recover(z**2,z**3,0)[0],pair,atol=1e-12,rtol=0)
        y = evolve(cyclic(pair))[...,0,0]
        floor = abs(y[0]-y[1])/2
        for n in (32,128,512):
            raw = x[:,:,:n]
            two = hist(raw[...,:2].sum(-1)%4)
            three = hist(raw[...,2:].sum(-1)%4)
            assert np.array_equal(two[0],two[1])
            args = np.fft.fft(two),np.fft.fft(three)
            ridge,clip = recover(*args,.002)
            plain,negative = recover(*args,0)
            direct = hist(raw.reshape(2,256,-1))
            estimates = np.stack([ridge,plain,two,direct])
            losses = abs(evolve(cyclic(estimates))[...,0,0]-y).mean(1)
            tv = abs(estimates-pair).sum(-1).mean(1)/2
            for i in range(256):
                yield b,i,n,floor[i],*losses[:,i],*tv[:,i],clip[:,i].mean(),negative[:,i].mean()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path n floor ridge plain naive direct tvR tvP tvN tvD clipR clipP'.split())
        out.writerows(trial())
