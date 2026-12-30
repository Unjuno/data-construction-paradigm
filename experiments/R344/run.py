import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R343.run import np, trial, GAPS, SHIFTS
from R334.run import matched, evaluate, features, fit


def replay(rows):
    seed = int(rows[0,0])
    start = perf_counter()
    assert np.array_equal(np.asarray(trial(seed))[:,:9],rows[:,:9])
    verify = perf_counter()-start
    ranker,setup,training,reads = fit(seed)
    rng = np.random.default_rng([343,seed,1])
    start = perf_counter()
    layouts,inputs = [],[]
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                for sign,side,obs in matched(rng,g,d):
                    assert len(inputs)%2==side
                    assert np.array_equal(rows[len(inputs)//2,:5],[seed,g,d,rep,sign])
                    z,x,_ = features(obs)
                    layouts.append(z)
                    inputs.append(x)
    best = ranker.predict(np.vstack(inputs)).reshape(-1,5).argmax(1)
    ranking = perf_counter()-start
    result = []
    for i,row in enumerate(rows):
        _,g,d,_,sign = map(int,row[:5])
        risk = [evaluate(layouts[j][best[j]],g,d,sign) for j in (2*i,2*i+1)]
        result.append([*map(int,row[:5]),*np.where(row[5:8]>.5,1,-1),*risk,
                       reads,setup,training,ranking,verify])
    return result


if __name__=='__main__':
    data = np.loadtxt(root/'R343/expansion.csv',delimiter=',',skiprows=1).reshape(16,504,-1)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign fine duplicate single left right reads setup training ranking verify'.split())
        for rows in pool.map(replay,data):
            out.writerows(rows)
            f.flush()
