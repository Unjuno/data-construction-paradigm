import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R419.run import target,train,MASKS,np


def search(rng,source):
    library = rng.permuted(np.tile(np.arange(16),(128,1)),axis=1)<8
    traces = rng.random((2,64,16))<np.where(source[:,None,:],.95,.45)
    counts = traces.sum(1)
    scores = abs((2*library-1)@counts.T).max(1)
    chosen = scores.argmin()
    schedules = np.tile(library[[0,chosen],None,:],(1,4,1))
    independent = rng.permuted(np.tile(np.arange(16),(4,1)),axis=1)<8
    schedules = np.concatenate([schedules,independent[None]])
    assert (schedules.sum(2)==8).all()
    return schedules,chosen


def trial():
    pair = (.45,.55)
    ys = [target(.70,p) for p in pair]
    mid = np.mean(ys)
    index = np.tile(np.arange(16),(4,1))
    for seed in range(421000,421512):
        rng = np.random.default_rng(seed)
        idx,sign,_ = train(rng)
        mask = MASKS[idx[0]].reshape(4,2)
        change,jump = rng.random((2,4,16))
        patterns = np.stack([(index[0]//k)%2==0 for k in (8,1,2,4)])
        schedules,chosen = search(rng,patterns[:2])
        for drift,vector in enumerate(patterns):
            pattern = np.tile(vector,(4,1))
            overlap = abs(((2*schedules-1)*(2*pattern-1)).sum((1,2)))/64
            for phase in (0,1):
                rates = np.where(pattern==phase,.45,.95)
                for p,y in zip(pair,ys):
                    d = (change<rates)*(1+(jump<p))
                    bit = (d!=0)*mask[np.arange(4)[:,None],d-1]
                    other = (d!=0)-bit
                    margin = sign[0]*np.where(schedules,bit,-other).sum((1,2))
                    full = (d==2).sum()-(d==1).sum()
                    preds = np.choose(1+np.sign(np.r_[margin,full]),[ys[0],mid,ys[1]])
                    yield seed,drift,phase,p,idx[0]+1,y,mid,chosen,*overlap,*preds


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed drift phase p mask truth binary chosen ov0 ov1 ov2 random selected independent full'.split())
        out.writerows(trial())
