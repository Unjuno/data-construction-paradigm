import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R306.run import np,panels,risk,select,solve


def spectral(x,threshold):
    z = x.astype(float)
    z -= z.mean(0)
    adj = np.maximum(z.T@z,0)
    np.fill_diagonal(adj,0)
    adj[adj<threshold*adj.max()] = 0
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


def subset(x,order,window):
    z = x[:,order]
    if window:
        counts = np.lib.stride_tricks.sliding_window_view(z,4,axis=1).sum(2)
        start = counts.argmax(1)
        pos = np.arange(z.shape[1])-start[:,None]
        z = z & (pos>=0) & (pos<4)
    else:
        z = z[z.argmax(1)+z[:,::-1].argmax(1)>=z.shape[1]-4]
    z = z[z.sum(1)>=2]
    selected,_,_ = solve(z)
    return order[selected],len(z)


def trial():
    for seed in range(309000,309128):
        rng = np.random.default_rng(seed)
        raw = panels(rng)
        perm = rng.permutation(24)
        x = np.concatenate([raw[:,:1024,:24],raw[:,1024:,8:]],axis=1)[:,:,perm]
        noisy = x | (rng.random(x.shape)<.05)
        locked = []
        for t in (0,.1):
            start = perf_counter()
            order = spectral(noisy.reshape(-1,24),t)
            build = perf_counter()-start
            for w in (0,1):
                start = perf_counter()
                z,n = subset(noisy[1],order,w)
                locked.append((z,n,build+perf_counter()-start))
        start = perf_counter()
        z = select(rng,noisy[1])+12
        locked.append((z,(noisy[1].sum(1)>=2).sum(),perf_counter()-start))
        for arm,(z,n,cost) in enumerate(locked):
            offsets = perm[z]-12
            scores = [risk(offsets,shift=d) for d in (2,4,6)]
            yield [seed,arm,','.join(map(str,offsets)),n,np.mean(scores),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets retained mae seconds'.split())
        out.writerows(trial())
