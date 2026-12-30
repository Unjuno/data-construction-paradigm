import sys
import csv
from pathlib import Path
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R328.run import fit, np, simulate, features, GAPS, SHIFTS, score
from R329.run import count_long


def reconstruct(bits, rng):
    member = rng.integers(2, size=bits.shape)
    for name, masks in [('duplicate',(True,True)), ('random',(member==0,member==1)),
                        ('left',(True,False)), ('right',(False,True))]:
        obs = np.stack([bits & mask for mask in masks],axis=-1)
        assert np.array_equal(obs.any(-1), bits)
        if name != 'duplicate':
            assert obs.sum()==bits.sum()
        yield name, obs.reshape(len(bits),-1)


def matched(rng, jitter, g, d):
    obs = simulate(rng,8192,g,d)
    yield 'fine', obs
    yield from reconstruct(obs.reshape(16,30,2).any(-1), jitter)


def trial():
    for seed in range(333000,333008):
        model, setup, training, reads = fit(seed)
        rng = np.random.default_rng([333,seed,1])
        jitter = np.random.default_rng([333,seed,2])
        cells = []
        start = perf_counter()
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    for s, obs in matched(rng,jitter,g,d):
                        z,x,_ = features(obs)
                        cells.append((g,d,rep,s,z,x,3*int(count_long(obs)>=2)))
        calibration = perf_counter()-start
        start = perf_counter()
        best = model.predict(np.vstack([c[5] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        for i,(g,d,rep,s,z,x,rule) in enumerate(cells):
            vals = np.array([score(row,(0,1,g,g+1),d) for row in z])
            yield [seed,g,d,rep,s,best[i],vals[best[i]],vals[rule],vals.min(),*vals,
                   reads,setup,training,calibration,infer]


if __name__ == '__main__':
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep sensor chosen learned t2 oracle a b c d e reads setup_s train_s cal_s infer_s'.split())
        out.writerows(trial())
