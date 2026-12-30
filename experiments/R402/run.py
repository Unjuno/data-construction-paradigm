import csv
import sys
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R400.run import np,scan,laws,policy,indicators,TRUE,BLOCK,DEN,maps,select


def action(scores,raw):
    tied = scores==scores.max()
    return tied & (raw==raw[tied].max())


def mean(y,win):
    return F(int(y[win].sum()),int(win.sum()))


def validate(code,batches,hits,half):
    raw = batches@hits
    smooth = batches@half
    gain = F(0)
    for m in code:
        ix = [i for i in range(7) if m>>i&1]
        r,s = [a[:,ix].sum(1) for a in (raw,smooth)]
        for valid,shift in zip(r,s):
            train = r.sum(0)-valid
            gain += mean(valid,action(s.sum(0)-shift,train))-mean(valid,train==train.max())
    return gain


def trial():
    data = list(laws())
    _,hits,_,_ = scan(6)
    delta,transforms = maps(indicators(),hits)
    for seed in range(402000,402256):
        code = policy(np.random.default_rng(seed))
        for j,p,v in data:
            rng = np.random.default_rng([402,seed,j])
            batches = rng.multinomial(128,p.ravel(),size=4).reshape(4,*p.shape)
            assert (batches.sum((1,2))==128).all()
            start = perf_counter()
            gain = validate(code,batches,hits,transforms[8])
            cv_time = perf_counter()-start
            counts = batches.sum(0)
            start = perf_counter()
            step,_ = select(counts.sum(0),delta)
            gate_time = perf_counter()-start
            raw = counts@hits
            oracle = int((TRUE@v).max(1).sum())
            def risk(s):
                scores = counts@transforms[s]
                value = F(0)
                for m in code:
                    ix = [i for i in range(7) if m>>i&1]
                    win = action(scores[ix].sum(0),raw[ix].sum(0))
                    value += mean(BLOCK[m]@v,win)
                return (oracle-value)/(16*DEN)
            risks = {s:risk(s) for s in {16,8,step}}
            yield [seed,j,step,gain,int(gain>0),*[risks[s] for s in (16,8,step,8 if gain>0 else 16)],cv_time,gate_time]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed j step advantage use raw half gate chosen cv_s gate_s'.split())
        out.writerows(trial())
