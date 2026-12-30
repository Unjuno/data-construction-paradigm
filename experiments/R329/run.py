import csv
import sys
from pathlib import Path
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from R328.run import np, simulate, features, GAPS, SHIFTS, score


def count_long(obs):
    span = obs.shape[1]-1-obs.argmax(1)-obs[:, ::-1].argmax(1)
    return ((obs.sum(1)>=2) & (span>=8)).sum()


def replay(rows):
    for seed in range(328000, 328016):
        rng = np.random.default_rng([328, seed, 1])
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    row = next(rows)
                    key = [seed, g, d, rep]
                    assert key == [int(row[k]) for k in 'seed gap shift rep'.split()]
                    obs = simulate(rng, 8192, g, d)
                    z, _, _ = features(obs)
                    start = perf_counter()
                    n = count_long(obs)
                    elapsed = perf_counter()-start
                    risks = [score(a, (0,1,g,g+1), d) for a in z]
                    learned = risks[int(row['chosen'])]
                    rules = [risks[3 if n>=t else 0] for t in range(1,5)]
                    assert abs(learned-float(row['learned'])) < 1e-12
                    assert abs(rules[0]-float(row['span'])) < 1e-12
                    yield [*key, n, learned, *rules, elapsed]
    assert next(rows, None) is None


if __name__ == '__main__':
    with open(root/'R328/ranking.csv') as src, open(sys.argv[1], 'x') as dst:
        out = csv.writer(dst, lineterminator='\n')
        out.writerow('seed gap shift rep count learned t1 t2 t3 t4 count_s'.split())
        out.writerows(replay(csv.DictReader(src)))
