import sys
import csv
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R328.run import fit, np, simulate, features, GAPS, SHIFTS, score
from R329.run import count_long


def trial():
    for seed in range(330000, 330016):
        model, setup, training, reads = fit(seed)
        rng = np.random.default_rng([330, seed, 1])
        cells = []
        start = perf_counter()
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    obs = simulate(rng, 8192, g, d)
                    z, x, _ = features(obs)
                    cells.append((g, d, rep, z, x, 3*int(count_long(obs)>=2)))
        calibration = perf_counter()-start
        start = perf_counter()
        best = model.predict(np.vstack([c[4] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        freq = np.bincount(best, minlength=5)/len(best)
        for i, (g,d,rep,z,x,rule) in enumerate(cells):
            vals = np.array([score(row, (0,1,g,g+1), d) for row in z])
            yield [seed,g,d,rep,best[i],vals[best[i]],vals@freq,vals[rule],*vals,
                   reads,setup,training,calibration,infer]


if __name__ == '__main__':
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep chosen learned marginal t2 a b c d e reads setup_s train_s cal_s infer_s'.split())
        out.writerows(trial())
