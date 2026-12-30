import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R55.run import np,GRID,policies,table,calibrate,scores,evaluate


def posterior(k,estimate):
    if estimate==0:
        return .5 if k==0 else float(k>0)
    return expit(k*(np.log1p(-estimate)-np.log(estimate)))


def mismatch(tab,paths,e,estimate):
    mse = 0.
    for (d,h,k),count in paths.items():
        up = (h+k)//2
        a = e**(h-up)*(1-e)**up
        b = e**up*(1-e)**(h-up)
        _,base,scale = tab[d,h]
        q = posterior(k,estimate)
        mse += count/2*((a+b)*base+scale*(a*(1-q)**2+b*q*q))
    return mse


def run():
    paths = policies()
    short = dict(table(4,128,8))
    locked = []
    for seed in range(5600,5632):
        rng = np.random.default_rng(seed)
        for e in GRID:
            start = perf_counter()
            d,est = calibrate(rng,e)
            results = scores(short,paths,est)
            winner = min(results,key=lambda k:results[k][0])
            locked.append((seed,e,d,est,winner,perf_counter()-start))
    long = dict(table(32,8192,8))
    for seed,e,d,est,winner,cost in locked:
        row = [seed,e,d,est,winner,cost]
        for key in (winner,'lead2'):
            risk = mismatch(long,paths[key],e,est)
            oracle,probes,res = evaluate(long,paths[key],e)
            assert res<1e-9 and risk>=oracle-1e-12
            assert abs(mismatch(long,paths[key],e,e)-oracle)<1e-12
            row.extend([risk,oracle,probes])
        yield row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed e d estimate choice search_s selected true_selected probes lead2 true_lead2 lead2_probes'.split())
        out.writerows(run())
