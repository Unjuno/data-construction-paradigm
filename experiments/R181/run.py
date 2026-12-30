from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R179.run import np,batch,SPACINGS,moments
from R131.run import path_laws
from R166.run import STAT

PAIRS = ((.3,.9),(.45,.75))


def population(L,pair,d):
    rows = []
    for rho in pair:
        for p in .5+np.arange(-4,5)/(8*L):
            for law in range(2):
                prob = path_laws(p,rho if law else rho**d,3)[1][law]
                mu = prob@STAT
                rows.append([mu,prob@(STAT-mu)**2])
    return np.mean(rows,0)


def trial():
    start = perf_counter()
    prototypes = np.stack([population(12,PAIRS[0],d) for d in SPACINGS])
    for L in (12,32):
        for j,pair in enumerate(PAIRS):
            samples = []
            for k,rho in enumerate(pair):
                x = batch(18100+j,L,k,32768,rho,np.zeros((9,2,2)))[0]
                samples.append(np.stack([moments(z) for z in x]))
            for i,d in enumerate(SPACINGS):
                mu = population(L,pair,d)
                dist = np.linalg.norm(prototypes-mu,axis=1)
                ix = dist.argsort()
                a,b = [s[i] for s in samples]
                estimate = (a.mean(0)+b.mean(0))/2
                se = np.sqrt((a.var(0,ddof=1)+b.var(0,ddof=1))/len(a))/2
                yield [L,j,d,*mu,*estimate,*se,*dist,SPACINGS[ix[0]],dist[ix[1]]-dist[ix[0]],perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L shifted spacing mean variance sim_mean sim_var se_mean se_var d1 d3 d5 chosen gap elapsed_s'.split())
        out.writerows(trial())
