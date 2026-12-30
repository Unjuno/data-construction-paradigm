import sys
import csv
from pathlib import Path
from time import perf_counter
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R135.run import np,train
from R133.run import simulate
from R105.run import fit,predict,SIZES


def hits(rng,L,p,o,mode):
    pos = np.zeros(len(p),int)
    hit = np.zeros(len(p),bool)
    common = rng.random(len(p))<.6
    for i in range(L*L//2):
        fresh = rng.binomial(2,p)
        if i==0:
            pair = fresh
        else:
            keep = np.where(mode,common,rng.random(len(p))<.6)
            pair = np.where(keep,pair,fresh)
        first = np.where((pair==2)|((pair==1)&(o==1)),1,-1)
        hit |= pos+first>=L-1
        pos += 2*(pair-1)
    return hit.astype(float)


def sample(seed,L,n=4096):
    rng = np.random.default_rng([seed,136,L])
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    mode = rng.integers(2,size=n)
    p = .5+k/(8*L)
    x = simulate(rng,p,mode,16)
    z = k/4
    base = np.column_stack([z**j*s for j in range(4) for s in (1,1/L)]+[o/L])
    return x,base,(p,k,o,mode)


def matrix(x,base,mask):
    u = mask[x].mean(1,keepdims=True)
    return np.column_stack([base,base*u,base*u*u])


def learn(seed):
    clock = perf_counter()
    masks = [(r[1],r[2]) for r in train(seed)]
    masks.append(('none',np.zeros(27,bool)))
    discovery = perf_counter()-clock
    clock = perf_counter()
    rows = []
    for L in SIZES:
        x,base,(p,k,o,mode) = sample(seed,L)
        label = hits(np.random.default_rng([seed,137,L]),L,p,o,mode)
        rows.append((x,base,label))
    x,base,y = (np.concatenate(a) for a in zip(*rows))
    shared = perf_counter()-clock
    for name,mask in masks:
        start = perf_counter()
        model = fit(matrix(x,base,mask),y)
        yield seed,name,mask,model,discovery,shared,perf_counter()-start


def references(L):
    data = np.genfromtxt(root/'R131/matched.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    rows = data[(data['L']==L)&(data['rho']==.6)]
    assert (rows['k']==np.repeat(np.arange(-4,5),2)).all()
    return np.column_stack([rows['local'],rows['global_hit']]).reshape(9,2,2)


if __name__=='__main__':
    locked = [r for s in range(13600,13632) for r in learn(s)]
    t = references(32)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm mask mse mae bias discovery_s shared_s fit_s test_s pred_s'.split())
        for seed,name,mask,model,discovery,shared,cost in locked:
            if name=='learn':
                clock = perf_counter()
                x,base,(_,k,o,mode) = sample(seed,32)
                y = t[k+4,(o<0).astype(int),mode]
                test_s = perf_counter()-clock
            clock = perf_counter()
            pred = predict(model,matrix(x,base,mask))
            elapsed = perf_counter()-clock
            err = pred-y
            out.writerow([seed,name,''.join(map(str,mask.astype(int))),np.mean(err**2),
                          np.abs(err).mean(),err.mean(),discovery,shared,cost,test_s,elapsed])
