import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R451.run import np,observations,hist,recover,evolve,cyclic


def roots(second,third):
    z = np.ones_like(second)
    w = np.sqrt(second[...,1])
    z[...,1] = w*np.sign((w**3*third[...,1].conj()).real)
    z[...,3] = z[...,1].conj()
    z[...,2] = np.sqrt(np.maximum(0,second[...,2].real))*np.sign(third[...,2].real)
    raw = np.fft.ifft(z).real
    ordered = np.sort(raw,axis=-1)[...,::-1]
    threshold = ((ordered.cumsum(-1)-1)/np.arange(1,5)).max(-1,keepdims=True)
    result = np.maximum(raw-threshold,0)
    assert np.allclose(result.sum(-1),1)
    return result,raw.min(-1)<-1e-12


def trial():
    for b in range(16):
        pair,x = observations(452,b,512)
        z = np.fft.fft(pair)
        assert np.allclose(roots(z**2,z**3)[0],pair,rtol=0,atol=1e-12)
        y = evolve(cyclic(pair))[...,0,0]
        for n in (32,128,512):
            raw = x[:,:,:n]
            two = hist(raw[...,:2].sum(-1)%4)
            three = hist(raw[...,2:].sum(-1)%4)
            args = np.fft.fft(two),np.fft.fft(three)
            ridge,clip = recover(*args,.002)
            root,negative = roots(*args)
            estimates = np.stack([ridge,root,two])
            losses = abs(evolve(cyclic(estimates))[...,0,0]-y).mean(1)
            tv = abs(estimates-pair).sum(-1).mean(1)/2
            for i in range(256):
                yield b,i,n,*losses[:,i],*tv[:,i],clip[:,i].mean(),negative[:,i].mean()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path n ridge root naive tvR tvRoot tvN clipR clipRoot'.split())
        out.writerows(trial())
