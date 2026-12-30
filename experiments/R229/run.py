import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R227.run import np,draw,laws,counts,signed,ROOT
from R213.run import features

TRAIN = (.3,.6,.9)
TEST = (.35,.6,.85)


def train(seed,src,M):
    start = perf_counter()
    rng = np.random.default_rng([229,seed])
    labels = np.repeat([0,1],4096)
    state = labels*54+rng.integers(54,size=len(labels))
    assign = np.tile(np.repeat(TRAIN,[1365,1366,1365]),2)
    x = rng.multinomial(32,src[.6][state])
    z = x.copy()
    for rho in (.3,.9):
        ix = assign==rho
        z[ix] = rng.multinomial(32,src[rho][state[ix]])
    y = np.column_stack([labels,rng.permutation(labels)])*2-1
    w = rng.normal(size=(4,256))/.10
    b = rng.uniform(0,2*np.pi,256)
    gen = perf_counter()-start
    heads = []
    for data in (x,z):
        start = perf_counter()
        f = features(data,M,w,b)
        beta = np.linalg.solve(f.T@f+.001*len(f)*np.eye(256),f.T@y)
        heads.append((beta,perf_counter()-start))
    return w,b,heads,gen


def trial():
    old = np.genfromtxt(ROOT/'R225/shortlist.csv',delimiter=',',names=True)
    check = np.genfromtxt(ROOT/'R228/mixture.csv',delimiter=',',names=True).reshape(64,3)
    src = {r:laws(12,r) for r in TRAIN}
    targets = {r:laws(32,r) for r in TEST}
    c,m = counts(32)
    for i in range(64):
        seed = 22900+i
        idx = int(old[(old['seed']==22500+i)&(old['arm']==0)]['idx'][0])
        M = np.eye(4)[draw(np.random.default_rng(22500+i),264)[idx]]
        w,b,heads,gen = train(seed,src,M)
        start = perf_counter()
        f = features(c,np.eye(4),w,b)
        rules = np.stack([np.where(f@beta>0,-1.,1.).T for beta,_ in heads])
        infer = perf_counter()-start
        start = perf_counter()
        mass = np.stack([signed(src[r]@M,c,m) for r in TRAIN])
        exact = np.sign(np.stack([mass[1],mass.mean(0)]))
        ceiling = .5+abs(mass.mean(0)).sum()/2
        assert np.max(.5+rules@mass.mean(0)/2)<=ceiling+1e-12
        for j,rho in enumerate(TEST):
            delta = signed(targets[rho]@M,c,m)
            acc = .5+rules@delta/2
            baseline = .5+exact@delta/2
            np.testing.assert_allclose(baseline,[check[i,j][k] for k in ('single','mixture')],atol=1e-12,rtol=0)
            for arm in (0,1):
                yield [seed,rho,arm,idx,*acc[arm],baseline[arm],ceiling,gen,heads[arm][1],infer,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho mixed idx accuracy shuffled exact ceiling gen_s fit_s infer_s audit_s'.split())
        out.writerows(trial())
