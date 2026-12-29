import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R102.run import freeze,np,distribution,source
from R100.run import evaluate


def trial():
    start = perf_counter()
    bank = np.genfromtxt(Path(__file__).parents[1]/'R101/quantize.csv',delimiter=',',names=True)
    costs = freeze()
    row = source()
    scale = row['target']/row['variance']
    p = distribution(4,4)[1]
    options = [distribution(b,24//b)[1] for b in (4,8)]
    for j,cutoff in enumerate((0,-1.25)):
        r, = bank[bank['cutoff']==cutoff]
        ch = np.array([r['fp'],r['tp']])
        for flip in (0,.01,.05,.1,.25,.5):
            shifted = (1-flip)*ch+flip*ch[::-1]
            frozen = .5*((1-shifted)@costs[j,0]+shifted@costs[j,1])
            tuned = evaluate(shifted,p,options,scale)[3]
            assert tuned<=frozen+1e-14
            if flip==0:
                assert max(abs(x-r['adaptive']) for x in (frozen,tuned))<1e-14
            if flip==.5:
                assert abs(tuned-r['none'])<1e-14
            yield [cutoff,flip,*shifted,frozen,tuned,r['none'],perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('cutoff mismatch fp tp frozen tuned none cumulative_s'.split())
        out.writerows(trial())
