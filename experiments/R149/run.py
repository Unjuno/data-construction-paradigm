import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.special import expit
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R148.run import np,classify,channels,population
from R147.run import learn,PERM,predict,design
from R136.run import references,simulate


def product(w,a,b,y):
    d = a-b
    err = b-y
    return np.mean(err**2)+2*np.mean(w)*np.mean(err*d)+np.mean(w**2)*np.mean(d**2)


def diagnostic(seed,s,p,score):
    rng = np.random.default_rng([149,seed,s])
    odds = score[rng.choice(27,size=(4096,64),p=p)].sum(1)
    return dict(soft=expit(odds),hard=(odds>0).astype(float),equal=.5,ordinary=1.,invariant=0.,known=1.-s)


def deployment(seed):
    rng = np.random.default_rng([149,seed,2])
    k = rng.integers(-4,5,8192)
    o = rng.choice([-1,1],8192)
    mode = rng.integers(2,size=8192)
    x = simulate(rng,.5+k/256,mode,16)
    z = PERM[rng.integers(6,size=x.shape),x]
    base = np.column_stack([np.ones(len(k)),np.full(len(k),1/32),o/32])
    y = references(32)[k+4,(o<0).astype(int),mode]
    return (x,z),base,y


def infer(x,b,m,model):
    bits = m[:,x]
    f = bits.mean(2).T
    h = (bits[0]*bits[1]).mean(1,keepdims=True)
    return predict(model,design(b,f,h,0,1))


def trial():
    start = perf_counter()
    models = [(s,list(learn(s))[:2],classify(s)[0]) for s in range(14700,14732)]
    setup = perf_counter()-start
    v = channels(population(32))
    probs = [v[key].mean(0) for key in ('aligned','scrambled')]
    old = np.genfromtxt(root/'R147/invariant.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for seed,pair,score in models:
        start0 = perf_counter()
        weights = [diagnostic(seed,s,p,score) for s,p in enumerate(probs)]
        mid = perf_counter()
        views,base,y = deployment(seed)
        end = perf_counter()
        for s,x in enumerate(views):
            clock = perf_counter()
            a,b = [infer(x,base,r[2],r[3]) for r in pair]
            cost = perf_counter()-clock
            if s==0:
                ref = b
            else:
                np.testing.assert_allclose(ref,b,atol=1e-12,rtol=0)
            for name,w in weights[s].items():
                mse = product(w,a,b,y)
                prev = ''
                if name in ('ordinary','invariant'):
                    prev = old[(old['seed']==seed)&(old['arm']==name)]['mse'][s]
                yield seed,s,name,mse,prev,np.mean(w),np.mean(w**2),setup,mid-start0,end-mid,cost


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed scrambled arm mse exact weight weight2 setup_s diag_s test_s pred_s'.split())
        out.writerows(trial())
