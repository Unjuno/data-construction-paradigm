import sys
import csv
from pathlib import Path
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R328.run import fit, np, simulate, features, GAPS, SHIFTS, score
from R329.run import count_long


def matched(rng, g, d):
    obs = simulate(rng,8192,g,d)
    for sign, panel in [(1,obs),(-1,obs[:,::-1])]:
        bits = panel.reshape(16,30,2).any(-1)
        for side in (0,1):
            restored = np.zeros_like(panel)
            restored[:,side::2] = bits
            assert np.array_equal(restored.reshape(16,30,2).any(-1), bits)
            yield sign,side,restored


def evaluate(row,g,d,sign):
    sites = np.array([0,1,g,g+1])
    if sign==1:
        return score(row,sites,d)
    risk = score(row,-sites,-12-d)
    assert abs(risk-score(19-row,sites,d))<1e-12
    return risk


def trial():
    for seed in range(334000,334008):
        model, setup, training, reads = fit(seed)
        rng = np.random.default_rng([334,seed,1])
        cells = []
        start = perf_counter()
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    for sign, side, obs in matched(rng,g,d):
                        z,x,_ = features(obs)
                        cells.append((g,d,rep,sign,side,z,x,3*int(count_long(obs)>=2)))
        calibration = perf_counter()-start
        start = perf_counter()
        best = model.predict(np.vstack([c[6] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        for i,(g,d,rep,sign,side,z,x,rule) in enumerate(cells):
            vals = np.array([evaluate(row,g,d,sign) for row in z])
            yield [seed,g,d,rep,sign,side,best[i],vals[best[i]],vals[rule],vals.min(),*vals,
                   reads,setup,training,calibration,infer]


if __name__ == '__main__':
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep sign side chosen learned t2 oracle a b c d e reads setup_s train_s cal_s infer_s'.split())
        out.writerows(trial())
