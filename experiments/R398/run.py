import csv
import sys
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R395.run import np,scan,TRUE,freeze,BLOCK,DEN,choose
from R387.run import indicators

TRAIN = (0,1,3,5,7,9,11,13,15)
TEST = (2,6,10,14)
GRID = [F(j,8) for j in (0,1,2,4,6,8)]


def policy(rng):
    return freeze(rng.multinomial(8192,TRUE.ravel()/36864).reshape(7,2))[2][0][0]


def episode(rng,code,law,bits,training):
    prob,hits,aug,values = law
    def draw(n):
        return rng.multinomial(n,prob.ravel()).reshape(prob.shape)
    counts = draw(512)
    raw,full = [(counts@m).astype(np.int64) for m in (hits,aug)]
    feedback = draw(2048)@hits if training else TRUE@values
    freq = counts.sum(0)
    joint = bits.T@(freq[:,None]*bits)
    pairs = np.sort(joint[np.triu_indices(16,1)])
    sizes = bits.sum(1)
    energy = 0
    occupied = 0
    scores = np.zeros(len(GRID))
    for mask in code:
        idx = [i for i in range(7) if mask>>i&1]
        r,f,y = [m[idx].sum(0) for m in (raw,full,feedback)]
        energy += ((16*r-f)**2).sum()
        occupied += int(counts[idx].sum()>0)
        for j,a in enumerate(GRID):
            win = choose(r,f,a)
            scores[j] += y[win].mean()
    x = np.r_[np.sort(np.diag(joint)),pairs,freq@sizes,freq@(sizes**2),energy,occupied]
    if training:
        return x,(scores-scores[2])/2048
    return x,((TRUE@values).max(1).sum()-scores)/(16*DEN)


def split(h):
    prob,hits,aug,values = scan(h)
    states = [sum(int(b)<<i for i,b in enumerate(row)) for row in indicators()]
    index = {v:i for i,v in enumerate(states)}
    perm = [index[((v<<8)|(v>>8))&65535] for v in states]
    mixed = (prob+prob[:,perm])/2
    assert np.array_equal(mixed,mixed[:,perm])
    from itertools import combinations
    z = [sum(1<<j for j in row) for row in combinations(range(16),4)]
    lookup = {v:i for i,v in enumerate(z)}
    rotated = [lookup[((v<<8)|(v>>8))&65535] for v in z]
    assert np.array_equal(hits[perm],hits[:,rotated])
    reward = (values+values[:,rotated])//2
    assert np.allclose(mixed@hits,TRUE@reward/(16*DEN),atol=1e-14,rtol=0)
    return mixed,hits,aug,reward


def trial(seed):
    start = perf_counter()
    bits = indicators()
    laws = {h:scan(h) for h in TRAIN}
    laws.update({h:split(h) for h in TEST})
    rng = np.random.default_rng([seed,0])
    train = [episode(rng,policy(rng),laws[rng.choice(TRAIN)],bits,True) for _ in range(256)]
    x,y = map(np.stack,zip(*train))
    constant = y.mean(0).argmax()
    generation = perf_counter()-start
    start = perf_counter()
    model = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=12,random_state=seed,n_jobs=1)
    model.fit(x,y)
    fitting = perf_counter()-start
    rng = np.random.default_rng([seed,1])
    start = perf_counter()
    cells = []
    for rep in range(32):
        code = policy(rng)
        for h in TEST:
            feat,risk = episode(rng,code,laws[h],bits,False)
            cells.append((rep,h,feat,risk))
    testing = perf_counter()-start
    start = perf_counter()
    pred = model.predict(np.stack([r[2] for r in cells]))
    inference = perf_counter()-start
    rows = []
    for (rep,h,_,risk),p in zip(cells,pred):
        j = p.argmax()
        rows.append([seed,rep,h,j,constant,risk[j],risk[constant],*risk,*p,
                     generation,fitting,testing,inference])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rep h choice baseline learned constant r0 r1 r2 r4 r6 r8 p0 p1 p2 p4 p6 p8 generation fitting testing inference'.split())
        for rows in pool.map(trial,range(398000,398008)):
            out.writerows(rows)
            f.flush()
