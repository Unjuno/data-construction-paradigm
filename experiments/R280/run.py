import csv
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R279.run import F,tables,utility


def evidence(p):
    short = p@np.array([[1,0],[0,1],[1,0],[0,1]])
    out = []
    for first,second in ((short,p),(p,short)):
        joint = first.reshape(2,4,-1,1)*second.reshape(2,1,1,-1)
        out.append((joint[1]-joint[0]).reshape(4,-1))
    return np.stack(out,axis=1)


def trial():
    r = F(1,4)
    p = np.array(tables(r)[3,3],float).transpose(2,0,1)
    truth = evidence(p)
    ref,_ = utility(r)
    for i in range(4):
        for j in range(2):
            np.testing.assert_array_equal(truth[i,j],np.array(ref[i,j+2],float))
    optimal = truth.clip(min=0).sum(2).argmax(1)
    for seed in range(28840,28968):
        rng = np.random.default_rng(seed)
        observed = np.zeros((2,4,4),int)
        prev = 0
        for n in (1024,8192,65536):
            start = perf_counter()
            observed += np.stack([rng.multinomial(n-prev,q.ravel()) for q in p]).reshape(2,4,4)
            prev = n
            gen = perf_counter()-start
            start = perf_counter()
            est = evidence((observed+observed.transpose(0,2,1))/(2*n))
            route = est.clip(min=0).sum(2).argmax(1)
            rule = est>0
            fit = perf_counter()-start
            chosen = np.arange(4),route
            scores = (truth*rule).sum(2)
            yield [seed,n,'r'+''.join(map(str,route)),int(np.array_equal(route,optimal)),
                   scores[chosen].sum(),scores[:,0].sum(),truth[chosen].clip(min=0).sum(),gen,fit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n route recovered learned fixed oracle gen_s fit_s'.split())
        out.writerows(trial())
