from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R143.run import np,design,lock,references,predict
from R131.run import path_laws


def phases(pairs,o):
    first = (pairs==2)|((pairs==1)&(o[:,None,None]==1))
    second = pairs-first
    shifted = second[:,:,:3]+first[:,:,1:]
    return tuple(a@np.array([9,3,1]) for a in (pairs[:,:,:3],shifted))


def simulate(rng,p,o,mode,v=16):
    shape = (len(o),v,4)
    pairs = rng.binomial(2,p[:,None,None],size=shape)
    copy = rng.random(shape)<.6
    for j in (1,2,3):
        flag = np.where(mode[:,None],copy[:,:,0],copy[:,:,j])
        pairs[:,:,j] = np.where(flag,pairs[:,:,j-1],pairs[:,:,j])
    return phases(pairs,o)


def views(seed,L=32,n=4096):
    rng = np.random.default_rng([seed,144,L])
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    mode = rng.integers(2,size=n)
    p = .5+k/(8*L)
    x = simulate(rng,p,o,mode)
    base = np.column_stack([np.ones(n),np.full(n,1/L),o/L])
    return x,base,(p,k,o,mode)


def features(x,masks):
    bits = masks[:,x]
    return bits.mean(2).T,(bits[0]*bits[1:]).mean(2).T


def laws(L,o):
    result = []
    for k in range(-4,5):
        seq,w,_ = path_laws(.5+k/(8*L),.6,4)
        ids = phases(seq[None,:,:],np.array([o]))
        result.append(np.array([w@np.eye(27)[i[0]] for i in ids]))
    return np.stack(result,axis=1).reshape(2,18,27)


if __name__=='__main__':
    start = perf_counter()
    locked = [r for seed in range(14400,14432) for r in lock(seed) if r[3]]
    training = perf_counter()-start
    table = references(32)
    with open(sys.argv[1],'x') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed arm phase mse mae bias training_s test_s pred_s T D'.split())
        for seed,name,j,full,masks,model,*_ in locked:
            if j==0:
                clock = perf_counter()
                x,base,(_,k,o,mode) = views(seed)
                y = table[k+4,(o<0).astype(int),mode]
                inputs = [features(a,masks) for a in x]
                shared = perf_counter()-clock
            for phase,(f,h) in enumerate(inputs):
                clock = perf_counter()
                err = predict(model,design(base,f,h,j,1))-y
                out.writerow([seed,name,phase,np.mean(err**2),np.abs(err).mean(),err.mean(),
                              training,shared,perf_counter()-clock,*[''.join(map(str,m)) for m in masks[[0,j+1]]]])
