import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R227.run import np,draw,laws,counts,signed,ROOT


def trial():
    old = np.genfromtxt(ROOT/'R227/decisions.csv',delimiter=',',names=True)
    c,m = counts(32)
    src = [laws(12,r) for r in (.3,.6,.9)]
    tests = {r:laws(32,r) for r in (.35,.6,.85)}
    for seed in range(22500,22564):
        rows = old[(old['seed']==seed)&(old['arm']==0)]
        M = np.eye(4)[draw(np.random.default_rng(seed),264)[int(rows[0]['idx'])]]
        start = perf_counter()
        s = np.stack([signed(p@M,c,m) for p in src])
        rules = np.sign(np.stack([s[1],s.mean(0),np.sign(s).sum(0)]))
        setup = perf_counter()-start
        for rho,p in tests.items():
            start = perf_counter()
            z = signed(p@M,c,m)
            acc = .5+rules@z/2
            oracle = .5+abs(z).sum()/2
            if rho!=.6:
                row = rows[rows['rho']==rho][0]
                np.testing.assert_allclose([acc[0],oracle],[row['accuracy'],row['oracle']],atol=1e-12,rtol=0)
            yield [seed,rho,*acc,oracle,setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho single mixture vote oracle setup_s audit_s'.split())
        out.writerows(trial())
