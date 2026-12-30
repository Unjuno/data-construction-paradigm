import csv
import sys
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R385.run import scan, np, TRUE, DEN, freeze, readout
from R367.run import support


def indicators():
    states = set()
    for g in (4,5):
        for s in range(16):
            z = sorted(support(g,s))
            for mask in range(16):
                states.add(sum(1<<j for i,j in enumerate(z) if mask>>i&1))
    return np.array([[(v>>j)&1 for j in range(16)] for v in sorted(states)])


def trial():
    laws = {h:scan(h) for h in (0,1,2,4,8)}
    bits = indicators()
    from itertools import combinations
    layouts = np.array(list(combinations(range(16),4)))
    assert np.array_equal(bits[:,layouts].sum(2)>=2,laws[0][1])
    null = laws[0][0].sum(0)
    assert np.allclose(null@bits,15/64)
    maxima = (np.random.default_rng(387999).multinomial(512,null,size=1024)@bits).max(1)
    cut = int(np.quantile(maxima,.90,method='higher'))
    for seed in range(387000,387256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        for h,(prob,hits,aug,values) in laws.items():
            rng = np.random.default_rng([387,seed,h])
            counts = rng.multinomial(512,prob.ravel()).reshape(prob.shape)
            freq = counts.sum(0)@bits
            use = int(freq.max()<=cut)
            risks = [readout(policy,counts,obs,values) for obs in (hits,aug)]
            yield [seed,h,*risks,risks[use],use,cut,int(freq.max()),*freq]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h raw averaged chosen use_aug cut maximum'.split()+['c'+str(i) for i in range(16)])
        out.writerows(trial())
