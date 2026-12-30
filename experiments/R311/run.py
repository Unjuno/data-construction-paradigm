import csv
import sys
from itertools import product
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R310.run import np,panels,select,risk,coverage,TEST


def verify():
    r = F(1,20)
    for x,y in product(range(2),repeat=2):
        assert (x or r)*(y or r)==r*r+r*(1-r)*(x+y)+(1-r)**2*x*y
    for m in range(2,8):
        for t in range(m+1):
            probs = []
            for new in (0,1):
                value = F(0)
                for v in product(range(2),repeat=m-t+1-new):
                    if sum(v)+t+new>=2:
                        value += r**sum(v)*(1-r)**(len(v)-sum(v))
                probs.append(value)
            weight = m*r if t==0 else int(t==1)
            assert probs[1]-probs[0]==weight*(1-r)**m


def expected(rng,x,init,extend):
    i,j = np.triu_indices(24,1)
    z = x.astype(float)
    joint = (z.T@z)[i,j]
    freq = x.sum(0)
    scores = 19*joint+freq[i]+freq[j] if init else joint
    k = rng.choice(np.flatnonzero(scores==scores.max()))
    chosen = [i[k],j[k]]
    t = x[:,chosen].sum(1)
    for m in range(2,8):
        scores = 20*x[t==1].sum(0)
        if extend:
            scores += m*x[t==0].sum(0)
        scores[chosen] = -1
        idx = rng.choice(np.flatnonzero(scores==scores.max()))
        chosen.append(idx)
        t += x[:,idx]
    return np.array(chosen)


def trial():
    verify()
    for seed in range(311000,311256):
        rng = np.random.default_rng(seed)
        raw = panels(rng)[1]
        perm = rng.permutation(24)
        x = np.vstack((raw[:1024,:24],raw[1024:,8:]))[:,perm]
        u = rng.random(x.shape)
        locked = []
        for arm in range(5):
            tie = np.random.default_rng([seed,1])
            start = perf_counter()
            if arm<2:
                z = select(tie,x|(u<.05*arm))+12
            else:
                z = expected(tie,x,arm!=4,arm!=3)
            locked.append((perm[z]-12,perf_counter()-start))
        for arm,(z,cost) in enumerate(locked):
            yield [seed,arm,','.join(map(str,z)),coverage(z),*[risk(z,shift=d) for d in TEST],cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets coverage zero eight two four six minus4 twelve seconds'.split())
        out.writerows(trial())
