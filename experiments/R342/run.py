import csv
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R341.run import np, GAPS, SHIFTS, simulate, source, predict


def replay(rows):
    seed = int(rows['seed'][0])
    start = perf_counter()
    models = source(seed+100)
    fit = perf_counter()-start
    rng = np.random.default_rng([341,seed,1])
    fine = []
    for g in GAPS:
        for d in SHIFTS:
            for rep in range(4):
                obs = simulate(rng,8192,g,d)
                for sign in (1,-1):
                    row = rows[len(fine)]
                    assert [row[k] for k in 'seed gap shift rep sign'.split()]==[seed,g,d,rep,sign]
                    fine.append(obs[:,::sign])
    fine = np.stack(fine)
    pooled = np.repeat(fine.reshape(-1,16,30,2).any(-1),2,axis=2)
    start = perf_counter()
    check = predict(models,pooled)
    assert np.array_equal(check,np.stack([rows['peak'],rows['empty']],axis=1))
    pred = predict(models,fine)
    infer = perf_counter()-start
    return [[*r.tolist()[:5],r['peak'],r['empty'],*p,r['left'],r['right'],fit,infer]
            for r,p in zip(rows,pred)]


if __name__=='__main__':
    data = np.genfromtxt(root/'R341/paired.csv',names=True,delimiter=',').reshape(12,504)
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift rep sign peak empty finepeak fineempty left right fit infer'.split())
        for rows in pool.map(replay,data):
            out.writerows(rows)
