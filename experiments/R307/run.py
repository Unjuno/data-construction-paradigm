import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R306.run import np,panels,risk,select,solve


def spectral(x):
    z = x.astype(float)
    adj = z.T@z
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


def filtered(x,order):
    z = x[:,order]
    useful = z.sum(1)>=2
    local = z.argmax(1)+(z[:,::-1]).argmax(1)>=z.shape[1]-4
    selected,_,_ = solve(z[useful&local])
    return order[selected],1-local[useful].mean()


def trial():
    for seed in range(307000,307128):
        rng = np.random.default_rng(seed)
        raw = panels(rng)
        perm = rng.permutation(24)
        x = np.concatenate([raw[:,:1024,:24],raw[:,1024:,8:]],axis=1)[:,:,perm]
        locked = []
        for arm in range(4):
            start = perf_counter()
            if arm==3:
                z,drop = select(rng,x[1])+12,0
            else:
                order = spectral(x.reshape(-1,24)) if arm==0 else (
                    np.arange(24) if arm==1 else np.argsort(perm))
                z,drop = filtered(x[1],order)
                if arm==2:
                    assert drop==0
            locked.append((z,drop,perf_counter()-start))
        for arm,(z,drop,cost) in enumerate(locked):
            offsets = perm[z]-12
            scores = [risk(offsets,shift=d) for d in (2,4,6)]
            yield [seed,arm,','.join(map(str,offsets)),drop,np.mean(scores),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets dropped mae seconds'.split())
        out.writerows(trial())
