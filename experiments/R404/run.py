import csv
import sys
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R400.run import np,scan,policy,indicators,TRUE,BLOCK,DEN,maps,select


from itertools import combinations
from R402.run import action,validate,mean


def laws(distance=7):
    prob,hits,_,values = scan(6)
    states = [sum(int(b)<<i for i,b in enumerate(row)) for row in indicators()]
    layouts = [sum(1<<i for i in z) for z in combinations(range(16),4)]
    def inverse(seq):
        lookup = {z:i for i,z in enumerate(seq)}
        return [lookup[((z>>distance)|(z<<(16-distance)))&65535] for z in seq]
    shifted = prob[:,inverse(states)]
    rotated = values[:,inverse(layouts)]
    for j in range(4,9):
        p = (j*prob+(8-j)*shifted)/8
        numer = j*values+(8-j)*rotated
        assert (numer%8==0).all()
        v = numer//8
        assert np.allclose(p@hits,TRUE@v/(16*DEN),atol=1e-14,rtol=0)
        if j==8:
            assert np.array_equal(p,prob) and np.array_equal(v,values)
        yield j,p,v


def trial():
    data = list(laws())
    _,hits,_,_ = scan(6)
    delta,transforms = maps(indicators(),hits)
    for seed in range(404000,404256):
        code = policy(np.random.default_rng(seed))
        for j,p,v in data:
            rng = np.random.default_rng([404,seed,j])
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
