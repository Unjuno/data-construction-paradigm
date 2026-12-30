import csv
import sys
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R382.run import np,freeze,TRUE,R,FULL,DEN,BLOCK,average,evaluate
from R367.run import support


def scan():
    counts = [Counter(),Counter()]
    for i,g in enumerate((4,5)):
        for s in range(16):
            sites = sorted(support(g,s))
            for bits in product((0,1),repeat=4):
                subset = sum(1<<j for j,b in zip(sites,bits) if b)
                counts[i][subset] += 15**sum(bits)
    states = sorted(counts[0].keys()|counts[1].keys())
    weights = np.array([[c[state] for state in states] for c in counts])
    layouts = [sum(1<<j for j in z) for z in combinations(range(16),4)]
    hits = np.array([[(s&z).bit_count()>=2 for z in layouts] for s in states],dtype=float)
    assert np.array_equal(weights@hits,R)
    joint = TRUE@weights
    assert joint.sum()==DEN
    index = {z:i for i,z in enumerate(layouts)}
    aug = np.zeros_like(hits)
    for j in range(16):
        perm = [index[((z<<j)|(z>>(16-j)))&65535] for z in layouts]
        aug += hits[:,perm]
    assert np.array_equal(weights@aug,16*R)
    return joint/DEN,hits,aug


def readout(frozen,counts,hits):
    empirical = counts@hits
    @lru_cache(None)
    def utility(mask):
        scores = empirical[[i for i in range(7) if mask>>i&1]].sum(0)
        wins = scores==scores.max()
        true = BLOCK[mask]@R[:,wins]
        return F(int(true.sum()),len(true))
    def regret(code):
        return (int(FULL)-sum(utility(m) for m in code))/DEN
    return [average(policy,regret) for policy in frozen]


def trial():
    prob,hits,aug = scan()
    for seed in range(384000,384256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        frozen = freeze(src.reshape(7,2))
        exact = evaluate(frozen,TRUE)
        rng = np.random.default_rng([384,seed,1])
        counts = np.zeros_like(prob,dtype=int)
        for n in (512,2048,8192):
            counts += rng.multinomial(n-counts.sum(),prob.ravel()).reshape(prob.shape)
            risk = readout(frozen,counts,hits)
            assert all(r>=e for r,e in zip(risk,exact))
            pooled = readout(frozen,counts,aug)
            assert all(r>=e for r,e in zip(pooled,exact))
            yield [seed,n,*risk,*pooled,*exact,*counts.sum(1)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n five free nested aug5 aug6 augN exact5 exact6 exactN'.split()+['group'+str(i) for i in range(7)])
        out.writerows(trial())
