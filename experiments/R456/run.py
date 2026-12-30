import sys
import csv
from pathlib import Path
from scipy.linalg import hadamard
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R455.run import np,sample,bit,distribution

H = hadamard(16)


def normalize(x):
    total = x.sum(-1,keepdims=True)
    return np.divide(x,total,out=np.full_like(x,1/16),where=total>0)


def project(x):
    ordered = np.sort(x,axis=-1)[...,::-1]
    threshold = ((ordered.cumsum(-1)-1)/np.arange(1,17)).max(-1,keepdims=True)
    return np.maximum(x-threshold,0)


def histogram(x):
    return np.stack([(x==j).mean(-1) for j in range(16)],axis=-1)


def trial():
    for b in range(16):
        pair,raw = sample(456,b)
        x = raw.reshape(2,256,640)
        assert np.allclose(normalize(pair),pair)
        assert np.allclose(project((1+(pair@H[1:].T)@H[1:])/16),pair)
        cycle = normalize((x.reshape(2,256,16,40)==np.arange(16)[:,None]).mean(-1))
        signed = H[np.arange(1,16)[:,None],x[...,:630].reshape(2,256,15,42)]
        balanced = project((1+signed.mean(-1)@H[1:])/16)
        laws = np.stack([pair,np.full_like(pair,1/16),bit(raw,0),cycle,balanced,
                         histogram(x[...,:160]),histogram(x)])
        assert np.allclose(laws.sum(-1),1)
        y = distribution(laws)
        for i,row in enumerate(zip(*[abs(z[1:]-z[0]).sum(-1).mean(1).T/2 for z in (laws,y)])):
            yield b,i,*row[0],*row[1]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path'.split()+[k+j for k in ('a','y') for j in ('Uniform','Fixed','Cycle','Had','Short','Full')])
        out.writerows(trial())
