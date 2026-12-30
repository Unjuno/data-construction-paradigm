import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R439.run import PAIRS,np,matrix,evolve


def ratio(freq):
    den = freq[...,1:].sum(-1)
    return np.divide(freq[...,2],den,out=np.full_like(den,.5),where=den>0)


def estimate(freq,order):
    fractions = ratio(freq)
    scores = ((fractions[:,None]-fractions[:,PAIRS])**2).sum(2)
    ids = np.arange(len(freq))
    best = order[ids,scores[ids[:,None],order].argmin(1)]
    groups = (freq[:,None]+freq[:,PAIRS])/2
    selected = groups[ids,best]
    rate = 1-freq[:,:,0].mean(1,keepdims=True)
    p = ratio(selected)
    fact = np.stack([np.broadcast_to(1-rate,p.shape),rate*(1-p),rate*p],axis=-1)
    return best,groups,selected,fact


def trial():
    for b in range(16):
        rate,phase,change,jump,tie = [np.random.default_rng([441,b,i]) for i in range(5)]
        r = rate.uniform(.4,.8,(256,1))
        shift = phase.integers(4,size=(256,1))
        active = change.random((256,4,256))<r[:,:,None]
        coins = jump.random(active.shape)
        order = tie.permuted(np.tile(np.arange(3),(256,1)),axis=1)
        for law,pattern in enumerate(([.15,.15,.85,.85],[.15,.85,.15,.85])):
            p = np.array(pattern)[(np.arange(4)-shift)%4]
            truth = np.stack([np.broadcast_to(1-r,p.shape),r*(1-p),r*p],axis=-1)
            oracle = ((p[:,None]-p[:,PAIRS])**2).sum(2).argmin(1)
            y = evolve(matrix(truth))[:,0,0]
            d = active*(1+(coins<p[:,:,None]))
            for n in (16,64,256):
                freq = np.stack([(d[:,:,:n]==k).mean(2) for k in range(3)],axis=-1)
                best,groups,selected,fact = estimate(freq,order)
                correct = groups[np.arange(256),oracle]
                mats = matrix(np.stack([freq,groups[:,1],selected,correct,fact]))
                assert np.allclose(mats.sum(-1),1)
                predictions = evolve(mats)[:,:,0,0]
                for i in range(256):
                    yield b,i,law,n,best[i],oracle[i],y[i],*predictions[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path law n best oracle truth rows frozen chosen correct fact'.split())
        out.writerows(trial())
