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
                counts[i][subset] += (32 if s%2==0 else 0)*15**sum(bits)
    states = sorted(counts[0].keys()|counts[1].keys())
    weights = np.array([[c[state] for state in states] for c in counts])
    layouts = [sum(1<<j for j in z) for z in combinations(range(16),4)]
    hits = np.array([[(s&z).bit_count()>=2 for z in layouts] for s in states],dtype=float)
    values = (weights@hits).astype(np.int64)

    joint = TRUE@weights
    assert joint.sum()==16*DEN
    index = {z:i for i,z in enumerate(layouts)}
    aug = np.zeros_like(hits)
    even = np.zeros_like(hits)
    for j in range(16):
        perm = [index[((z<<j)|(z>>(16-j)))&65535] for z in layouts]
        aug += hits[:,perm]
        if j%2==0:
            even += hits[:,perm]
    assert np.array_equal(weights@aug,256*R)
    assert np.array_equal(weights@even,8*values)
    bits = np.array([[(v>>j)&1 for j in range(16)] for v in states])
    assert (weights@bits==16*16**5*15//64).all()
    pairs = weights@(bits*np.roll(bits,-1,axis=1))
    assert np.ptp(pairs,axis=1).max()>0
    return joint/(16*DEN),hits,aug,even,values,bits,pairs


def readout(policy,counts,hits,values):
    empirical = counts@hits
    full = int((TRUE@values).max(1).sum())
    @lru_cache(None)
    def utility(mask):
        scores = empirical[[i for i in range(7) if mask>>i&1]].sum(0)
        wins = scores==scores.max()
        true = BLOCK[mask]@values[:,wins]
        return F(int(true.sum()),len(true))
    def regret(code):
        return (full-sum(utility(m) for m in code))/(16*DEN)
    return average(policy,regret)


def trial():
    prob,hits,aug,even,values,bits,pairs = scan()
    print('adjacent pair probabilities',pairs[:,:2]/(16*16**5))
    for seed in range(388000,388256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        rng = np.random.default_rng([388,seed,1])
        counts = rng.multinomial(512,prob.ravel()).reshape(prob.shape)
        freq = counts.sum(0)@bits
        use = int(freq.max()<=144)
        risks = [readout(policy,counts,m,values) for m in (hits,aug,even)]
        yield [seed,*risks,risks[use],use,*freq]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed raw averaged even chosen use'.split()+['c'+str(i) for i in range(16)])
        out.writerows(trial())
