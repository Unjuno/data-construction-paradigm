import sys
import csv
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R59.run import np,ERRORS,policies,table,draw,learn,decoders,score


def trial():
    paths = policies()['fixed8']
    locked = []
    for s in range(6000,6032):
        start = perf_counter()
        models = learn(*draw(s,32768),paths)
        locked.append((s,models,perf_counter()-start))
    tab = dict(table(32,8192,8))
    controls = decoders(tab,paths)
    for seed,models,cost in locked:
        for key,q in {**models,**controls}.items():
            persistent = np.mean([score(tab,paths,e,q) for e in ERRORS])
            redraw = score(tab,paths,ERRORS.mean(),q)
            yield seed,key,persistent,redraw,cost


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed model persistent redraw train_s'.split())
        out.writerows(trial())
