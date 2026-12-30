import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R112.run import np,design,moments,estimate,fit,predict,reference,hits,SIZES,sample

NAMES = ('learn','parity','contiguous','shuffled','known')


def match(x):
    x = x.astype(float)
    sq = (x*x).mean(0)
    cost = sq[:,None]+sq[None,:]-2*(x.T@x)/len(x)
    i,j = np.triu_indices(128,1)
    free = np.ones(128,bool)
    edges = []
    for idx in np.argsort(cost[i,j],kind='stable'):
        a,b = i[idx],j[idx]
        if free[a] and free[b]:
            free[[a,b]] = False
            edges.append((a,b))
    return np.array(sorted(edges))


def groups(edges):
    mask = np.zeros(128,bool)
    mask[edges[:32].ravel()] = True
    assert mask.sum()==64
    return mask


def discover(x,seed):
    rng = np.random.default_rng([seed,113,1])
    clock = perf_counter()
    edges = match(x)
    elapsed = perf_counter()-clock
    fake = match(rng.permuted(x,axis=0))
    return edges,fake,elapsed


def learn(seed,rate=.5,n=256):
    rng = np.random.default_rng(seed)
    perm = np.random.default_rng([seed,113]).permutation(128)
    xs,ys,ms = [],[],[]
    clock = perf_counter()
    for L in SIZES:
        x,p,o,_,pairs,_ = sample(rng,L,2048,rate)
        slots = pairs[:,perm]
        if L==4:
            edges,fake,search = discover(slots[:n],seed)
            masks = [groups(edges),np.arange(128)%2==0,np.arange(128)<64,
                     groups(fake),perm%2==0]
        block = []
        for mask in masks:
            h = np.column_stack([slots[:,m].mean(1)-1 for m in (mask,~mask)])
            np.testing.assert_array_equal(h.mean(1),x[:,0])
            block.append(moments(h))
        ms.append(block)
        xs.append(x)
        ys.append(hits(rng,L,p,o))
    x,y = np.vstack(xs),np.concatenate(ys).astype(float)
    shared = perf_counter()-clock
    for i,(name,mask) in enumerate(zip(NAMES,masks)):
        clock = perf_counter()
        params = estimate(np.array(ms)[:,i])
        model = fit(design(x,'learn',params),y)
        cost = perf_counter()-clock
        original = mask[np.argsort(perm)]
        cut = np.mean(original[:64]!=original[64:])
        recovery = ''
        if name in ('learn','shuffled'):
            a,b = (edges if name=='learn' else fake).T
            recovery = np.mean(abs(perm[a]-perm[b])==64)
        yield seed,name,params,model,cut,recovery,search,shared,cost


def execute(filename,first,rate,n):
    rows = [r for s in range(first,first+32) for r in learn(s,rate,n)]
    clock = perf_counter()
    _,t = reference(32)
    audit = perf_counter()-clock
    with open(filename,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed name cut recovery slope mse mae search_s shared_s fit_s test_s pred_s audit_s'.split())
        for seed,name,params,model,cut,recovery,search,shared,cost in rows:
            if name=='learn':
                clock = perf_counter()
                x,_,o,k,_,_ = sample(np.random.default_rng([seed,1]),32,4096,rate)
                y = t[(o<0).astype(int),k+4]
                test_s = perf_counter()-clock
            clock = perf_counter()
            err = predict(model,design(x,'learn',params))-y
            out.writerow([seed,name,cut,recovery,params[1][0,0],np.mean(err**2),np.abs(err).mean(),
                          search,shared,cost,test_s,perf_counter()-clock,audit])


if __name__=='__main__':
    execute(sys.argv[1],11300,.5,256)
