import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R456.run import np,sample,H,normalize,project,histogram,distribution


def sensors(prefix,b):
    if prefix==45703:
        prior,events = [np.random.default_rng([prefix,16,b,i]) for i in range(2)]
        q = prior.dirichlet([8,3,2]+[1/13]*13,256)
        pair = np.stack([q,np.roll(q,8,axis=1)])
        u = events.random((256,640))
        raw = (u[...,None]>q.cumsum(1)[:,None,:-1]).sum(-1)
        x = np.stack([raw,(raw+8)%16])
    else:
        pair,raw = sample(prefix,b)
        x = raw.reshape(2,256,640)
    cycle = normalize((x.reshape(2,256,16,40)==np.arange(16)[:,None]).mean(-1))
    signed = H[np.arange(1,16)[:,None],x[...,:630].reshape(2,256,15,42)]
    balanced = project((1+signed.mean(-1)@H[1:])/16)
    counts = np.rint(histogram(x)*640).astype(int)
    shifts = np.arange(10)
    packed = np.packbits(((counts[...,None]>>shifts)&1).reshape(2,256,160),axis=-1)
    restored = np.unpackbits(packed,axis=-1).reshape(2,256,16,10)@(1<<shifts)
    assert np.array_equal(restored,counts)
    return pair,np.stack([cycle,balanced,histogram(x[...,:160])]),restored/640


def tv(y,q):
    return abs(y-q).sum(-1).mean(1)/2


def calibrate():
    grid = np.arange(21)/20
    scores = np.zeros((21,3))
    for b in range(4):
        q,x,_ = sensors(45701,b)
        for i,w in enumerate(grid):
            scores[i] += tv((1-w)*x+w/16,q).mean(1)/4
    return grid[scores.argmin(0)]


def trial():
    start = perf_counter()
    weights = calibrate()
    print('fit',weights,perf_counter()-start)
    w = weights[:,None,None,None]
    for prefix in (45702,45703):
        for b in range(16):
            q,x,full = sensors(prefix,b)
            laws = np.concatenate([x,(1-w)*x+w/16,full[None]])
            active = tv(laws,q)
            endpoint = tv(distribution(laws),distribution(q))
            for i in range(256):
                yield prefix,b,i,*weights,*active[:,i],*endpoint[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('prefix batch path wc wh ws'.split()+[k+j for k in 'ay' for j in ('C','H','S','Ct','Ht','St','Full')])
        out.writerows(trial())
