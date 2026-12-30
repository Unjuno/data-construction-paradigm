import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R418.run import train,MASKS
from R416.run import E,J,K,endpoint,np


def target(rate,p):
    active = (1-rate)*E+rate*((1-p)*J+p*K)
    v = E[0]
    for _ in range(256):
        v = v@((1-2/256)*E+2/256*active)
    assert abs(v[0]-endpoint(active,8))<1e-12
    roots = np.array([1,1j,-1,-1j])
    h = 2**32
    z = 2*rate/h*((1-p)*roots+p*roots**2-1)
    logmag = .5*np.log1p(2*z.real+abs(z)**2)
    y = np.exp(h*(logmag+1j*np.arctan2(z.imag,1+z.real))).real.mean()
    assert abs(y-endpoint(active,32))<1e-12
    return y


def trial():
    pair = (.45,.55)
    laws = {r:[target(r,p) for p in pair] for r in (.45,.75,.95)}
    for seed in range(419000,419512):
        rng = np.random.default_rng(seed)
        idx,sign,total = train(rng)
        mask = MASKS[idx[0]].reshape(4,2)
        change,jump = rng.random((2,4,16))
        for r,ys in laws.items():
            for p,y in zip(pair,ys):
                d = (change<r)*(1+(jump<p))
                bit = (d!=0)*mask[np.arange(4)[:,None],d-1]
                other = (d!=0)-bit
                frozen = sign[0]*(32*bit.sum()-total[0])
                alt = sign[0]*(bit[:,:8].sum()-other[:,8:].sum())
                full = (d==2).sum()-(d==1).sum()
                mid = np.mean(ys)
                preds = np.choose(1+np.sign([frozen,alt,full]),[ys[0],mid,ys[1]])
                yield seed,r,p,idx[0]+1,y,mid,*preds


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate p mask truth binary frozen alt full'.split())
        out.writerows(trial())
