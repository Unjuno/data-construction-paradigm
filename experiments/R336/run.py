import sys
import csv
from pathlib import Path
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R328.run import fit, np, simulate, features, GAPS, SHIFTS, score
from R329.run import count_long


from R334.run import matched, evaluate
from R335.run import direction


def trial():
    for seed in range(336000,336012):
        model, setup, training, reads = fit(seed)
        rng = np.random.default_rng([336,seed,1])
        cells = []
        start = perf_counter()
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    for sign, side, obs in matched(rng,g,d):
                        z,x,_ = features(obs)
                        pred = direction(obs.reshape(16,30,2).any(-1))
                        cells.append((g,d,rep,sign,side,z,x,3*int(count_long(obs)>=2),pred))
        calibration = perf_counter()-start
        start = perf_counter()
        best = model.predict(np.vstack([c[6] for c in cells])).reshape(-1,5).argmax(1)
        infer = perf_counter()-start
        for i,(g,d,rep,sign,side,z,x,rule,pred) in enumerate(cells):
            vals = np.array([evaluate(row,g,d,sign) for row in z])
            yield [seed,g,d,rep,sign,side,pred,best[i],vals[best[i]],vals[rule],vals.min(),*vals,
                   reads,setup,training,calibration,infer]


if __name__ == '__main__':
    with open(sys.argv[1], 'x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('seed gap shift rep sign side pred chosen learned t2 oracle a b c d e reads setup_s train_s cal_s infer_s'.split())
        out.writerows(trial())
