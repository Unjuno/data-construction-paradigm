import sys
import csv
from pathlib import Path
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R334.run import matched, evaluate, np, GAPS, SHIFTS, features


def direction(bits):
    n = bits.sum(1)
    if not ((n==1).any() and (n>1).any()):
        return 0
    center = (bits @ np.arange(bits.shape[1]))/n.clip(1)
    diff = np.median(center[n>1])-np.median(center[n==1])
    return 0 if abs(diff)<1e-10 else int(np.sign(diff))


def replay(rows):
    for seed in range(334000,334008):
        rng = np.random.default_rng([334,seed,1])
        for g in GAPS:
            for d in SHIFTS:
                for rep in range(4):
                    for sign, side, obs in matched(rng,g,d):
                        row = next(rows)
                        key = [seed,g,d,rep,sign]
                        assert key+[side]==[int(row[k]) for k in 'seed gap shift rep sign side'.split()]
                        z,_,_ = features(obs)
                        risk = evaluate(z[int(row['chosen'])],g,d,sign)
                        assert abs(risk-float(row['learned']))<1e-12
                        bits = obs.reshape(16,30,2).any(-1)
                        if side==0:
                            left, original = risk, bits
                            continue
                        assert np.array_equal(original,bits)
                        start = perf_counter()
                        pred = direction(bits)
                        elapsed = perf_counter()-start
                        assert pred == -direction(bits[:,::-1])
                        fixed = (left+risk)/2
                        blind = {-1:left,0:fixed,1:risk}[pred]
                        yield [*key,pred,left,risk,fixed,blind,risk if sign==1 else left,
                               (1+pred*sign)/2,elapsed]
    assert next(rows,None) is None


if __name__=='__main__':
    with open(root/'R334/mirror.csv') as src, open(sys.argv[1],'x') as dst:
        out = csv.writer(dst,lineterminator='\n')
        out.writerow('seed gap shift rep sign pred left right fixed blind informed accuracy seconds'.split())
        out.writerows(replay(csv.DictReader(src)))
