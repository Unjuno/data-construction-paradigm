import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R419.run import target,train,MASKS,np


def trial():
    pair = (.45,.55)
    ys = [target(.70,p) for p in pair]
    mid = np.mean(ys)
    index = np.tile(np.arange(16),(4,1))
    for seed in range(422000,423024):
        rng = np.random.default_rng(seed)
        idx,sign,_ = train(rng)
        mask = MASKS[idx[0]].reshape(4,2)
        change,jump = rng.random((2,4,16))
        odd = np.arange(4)[:,None]%2==1
        base = np.tile(rng.permutation(16)<8,(4,1))
        vector = np.tile(rng.permutation(16)<8,(4,1))
        schedules = np.stack([base,base^odd,rng.permuted(index,axis=1)<8])
        assert (schedules.sum(2)==8).all()
        for drift,pattern in enumerate((vector,vector^odd)):
            overlap = ((2*schedules-1)*(2*pattern-1)).sum((1,2))
            assert overlap[1-drift]==0
            for phase in (0,1):
                rates = np.where(pattern==phase,.45,.95)
                for p,y in zip(pair,ys):
                    d = (change<rates)*(1+(jump<p))
                    bit = (d!=0)*mask[np.arange(4)[:,None],d-1]
                    other = (d!=0)-bit
                    margin = sign[0]*np.where(schedules,bit,-other).sum((1,2))
                    full = (d==2).sum()-(d==1).sum()
                    preds = np.choose(1+np.sign(np.r_[margin,full]),[ys[0],mid,ys[1]])
                    yield seed,drift,phase,p,idx[0]+1,y,mid,*preds


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed drift phase p mask truth binary repeated complement independent full'.split())
        out.writerows(trial())
