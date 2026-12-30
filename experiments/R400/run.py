import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R398.run import np,scan,split,policy,indicators,TRUE,BLOCK,DEN
from R389.run import maps,select


def laws():
    prob,hits,aug,values = scan(6)
    even,_,_,symmetric = split(6)
    for j in range(4,9):
        p = ((j-4)*prob+(8-j)*even)/4
        v = ((j-4)*values+(8-j)*symmetric)//4
        assert np.allclose(p@hits,TRUE@v/(16*DEN),rtol=0,atol=1e-14)
        if j in (4,8):
            assert np.array_equal(v,symmetric if j==4 else values)
        yield j,p,v


def trial():
    data = list(laws())
    _,hits,aug,_ = scan(6)
    delta,transforms = maps(indicators(),hits)
    for seed in range(400000,400256):
        code = policy(np.random.default_rng(seed))
        for j,p,v in data:
            rng = np.random.default_rng([400,seed,j])
            counts = rng.multinomial(512,p.ravel()).reshape(p.shape)
            step,tests = select(counts.sum(0),delta)
            raw = counts@hits
            oracle = (TRUE@v).max(1).sum()
            def risk(pred):
                result = 0
                for m in code:
                    ix = [i for i in range(7) if m>>i&1]
                    z = pred[ix].sum(0)*513+raw[ix].sum(0)
                    result += (BLOCK[m]@v[:,z==z.max()]).mean()
                return (oracle-result)/(16*DEN)
            scores = {s:counts@transforms[s] for s in {step,8}}
            yield [seed,j,step,*tests,risk(raw),risk(scores[8]),risk(48*raw+counts@aug),risk(scores[step])]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed j step p1 p2 p4 p8 raw half fixed chosen'.split())
        out.writerows(trial())
