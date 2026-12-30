import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R389.run import np, scan, TRUE, freeze, readout, indicators, maps, select
from R382.run import R


def trial():
    laws = [scan(h) for h in (0,1,2)]
    bits = indicators()
    delta,transforms = maps(bits,laws[0][1])
    assert np.array_equal(laws[0][3],16*R)
    for seed in range(390000,390256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        for h,(prob,hits,aug,values) in enumerate(laws):
            rng = np.random.default_rng([390,seed,h])
            counts = np.zeros_like(prob,dtype=int)
            for n in (128,512,2048):
                prev = counts.copy()
                counts += rng.multinomial(n-counts.sum(),prob.ravel()).reshape(prob.shape)
                assert counts.sum()==n and (counts>=prev).all()
                step,tests = select(counts.sum(0),delta)
                peak = int((counts.sum(0)@bits).max())
                risks = {s:readout(policy,counts,transforms[s],values) for s in {1,16,step}}
                gate = risks[1 if peak<=144 else 16] if n==512 else ''
                yield [seed,h,n,step,*tests,peak,risks[16],risks[1],risks[step],gate]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h n step p1 p2 p4 p8 peak raw all chosen gate'.split())
        out.writerows(trial())
