"""Independent layout validation with direct counts and empirical readout winners."""
import csv
import sys
from fractions import Fraction as F
from run import DEN, TRUE, FULL, R, np, freeze, average, distribution

prob = distribution()
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==2560
for i in range(512):
    seed = 382000+i
    prefix = np.zeros(14,int)
    for r in rows[i*5:i*5+5]:
        assert int(r['seed'])==seed
        x = np.array([int(r['count'+str(j)]) for j in range(14)])
        assert (x>=prefix).all() and x.sum()==int(r['n'])
        prefix = x
    if i%32:
        continue
    policies = freeze(np.random.default_rng(seed).multinomial(8192,prob).reshape(7,2))
    for row in rows[i*5:i*5+5]:
        sample = np.array([int(row['count'+str(j)]) for j in range(14)]).reshape(7,2)
        def loss(code):
            total = F(0)
            for mask in code:
                idx = [j for j in range(7) if (mask>>j)&1]
                freq = sample[idx].sum(0)
                win = (freq if freq.any() else [1,3])@R
                best = win==win.max()
                real = TRUE[idx].sum(0)@R[:,best]
                total += F(int(real.sum()),len(real))
            return (int(FULL)-total)/DEN
        for k,p in zip(('five','free','nested'),policies):
            assert average(p,loss)==F(row[k])
