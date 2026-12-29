import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R109.run import np,features,fit,predict,reference,posterior,hits,sample,SIZES

ARMS = ('raw','hand','shrink','frozen','constant','oracle')


def train(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for L in SIZES:
        k = rng.integers(-4,5,2048)
        o = rng.choice([-1,1],2048)
        p = .5+k/(8*L)
        pairs = rng.binomial(2,p[:,None],size=(2048,128))
        halves = pairs.reshape(-1,2,64).mean(2)-1
        z = halves.mean(1)
        np.testing.assert_array_equal(z,pairs.mean(1)-1)
        obs = np.where((pairs==1).any(1),o,0)
        x = np.column_stack((z,obs,np.full(len(z),1/L)))
        rows.append((x,hits(rng,L,p,o),L**2*halves.prod(1)))
    return np.vstack([r[0] for r in rows]),np.concatenate([r[1] for r in rows]).astype(float),np.mean([r[2] for r in rows])


def design(x,arm,c):
    if arm in ('shrink','frozen'):
        x = x.copy()
        size = 1/x[:,2] if arm=='shrink' else 8
        x[:,0] *= c/(c+(size**2-c)/256)
    return features(x,int(arm!='raw'),1)


def lock(seed):
    clock = perf_counter()
    x,y,c = train(seed)
    assert 0<c<16
    shared = perf_counter()-clock
    for arm in ARMS:
        clock = perf_counter()
        model = fit(design(x,arm,c),y) if arm in ARMS[:4] else y.mean()
        yield seed,arm,c,shared,perf_counter()-clock,model
if __name__=='__main__':
    rows = [r for seed in range(11000,11032) for r in lock(seed)]
    start = perf_counter()
    p,t = reference(28)
    tab = posterior(p,t)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm c train_s fit_s mse mae test_s predict_s audit_s'.split())
        for seed,arm,c,shared,cost,model in rows:
            if arm=="raw":
                clock = perf_counter()
                x,_,o,k = sample(np.random.default_rng([seed,1]),28,4096)
                y = t[(o<0).astype(int),k+4]
                sample_s = perf_counter()-clock
            clock = perf_counter()
            if arm=='oracle':
                pred = tab[((x[:,0]+1)*128).astype(int),np.where(x[:,1]==0,2,x[:,1]<0)]
            elif arm=='constant':
                pred = np.full_like(y,model)
            else:
                pred = predict(model,design(x,arm,c))
            err = pred-y
            out.writerow([seed,arm,c,shared,cost,np.mean(err**2),np.abs(err).mean(),sample_s,perf_counter()-clock,audit])
