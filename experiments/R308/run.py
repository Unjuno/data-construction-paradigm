import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R306.run import np,panels,risk,select,solve


def spectral(x,centered):
    z = x.astype(float)
    if centered:
        z -= z.mean(0)
    adj = np.maximum(z.T@z,0)
    np.fill_diagonal(adj,0)
    n,labels = connected_components(adj,directed=False)
    order = []
    for k in range(n):
        idx = np.flatnonzero(labels==k)
        if len(idx)>1:
            a = adj[np.ix_(idx,idx)]
            _,v = np.linalg.eigh(np.diag(a.sum(1))-a)
            idx = idx[np.argsort(v[:,1],kind='stable')]
        order.extend(idx)
    return np.array(order)


from R307.run import filtered


def trial():
    for seed in range(308000,308128):
        rng = np.random.default_rng(seed)
        raw = panels(rng)
        perm = rng.permutation(24)
        x = np.concatenate([raw[:,:1024,:24],raw[:,1024:,8:]],axis=1)[:,:,perm]
        u = rng.random((4096,24))
        locked = []
        for r in (0,.01,.05):
            noisy = x.reshape(-1,24)|(u<r)
            for arm in (0,1):
                start = perf_counter()
                z,drop = filtered(x[1],spectral(noisy,arm))
                locked.append((r,arm,z,drop,perf_counter()-start))
        start = perf_counter()
        z,drop = filtered(x[1],np.argsort(perm))
        locked.append((0,2,z,drop,perf_counter()-start))
        start = perf_counter()
        z = select(rng,x[1])+12
        locked.append((0,3,z,0,perf_counter()-start))
        for r,arm,z,drop,cost in locked:
            offsets = perm[z]-12
            scores = [risk(offsets,shift=d) for d in (2,4,6)]
            yield [seed,r,arm,','.join(map(str,offsets)),drop,np.mean(scores),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate arm offsets dropped mae seconds'.split())
        out.writerows(trial())
