import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R184.run import np,paths,read,SPACINGS


def weight(delta,contrast):
    q = delta-delta.mean(1,keepdims=True)
    denom = (q*q).sum(1)
    num = -(q*contrast).sum(1)
    w = np.clip(np.divide(num,denom,out=np.zeros_like(num),where=denom>0),0,1)
    assert np.all((contrast+w[:,None]*delta).var(1)<=contrast.var(1)+1e-12)
    return w


def trial():
    for seed in range(18700,18892):
        start = perf_counter()
        data = [paths(seed,32,1860+i,p) for i,p in enumerate((.45,.75))]
        z = np.stack([[read(*r,d)[:,:2].reshape(32,128,2) for d in range(1,6)] for r in data])
        z = np.concatenate(z,axis=2)
        for d in SPACINGS:
            x,y = z[d-1].transpose(2,0,1)
            diff = y-x
            c = x-z[[1,3],:,:,0]
            weights = np.stack([weight(diff,v) for v in c])
            acc = []
            correct = []
            for w in (weights,0.,.5,np.roll(weights,1,axis=1)):
                l,h = c.mean(2)+w*diff.mean(1)
                pred = np.where(l*h<=0,3,np.where(l>0,1,5))
                correct.append(pred==d)
                acc.append((pred==d).mean())
            changes = [np.mean(correct[0]!=c) for c in correct[1:3]]
            yield [seed,d,*weights.mean(1),*acc,*changes,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing left right learned ignore equal previous vs_ignore vs_equal elapsed_s'.split())
        out.writerows(trial())
