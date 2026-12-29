from pathlib import Path
from time import perf_counter
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R115.run import np,lock,reference,design,predict,distribution


def probabilities(p):
    return np.stack(((1-p)**2,2*p*(1-p),p**2),axis=-1)


def passage(L,p,rho):
    # Position index is distance in pairs below the last even site L-2.
    n = L*L//2
    a = probabilities(p)
    mass = np.zeros((2,len(p),n+L//2,3))
    mass[:,:,L//2-1,:] = a
    hit = np.zeros((2,len(p)))
    for _ in range(n):
        nxt = rho*mass+(1-rho)*mass.sum(-1,keepdims=True)*a[:,None,:]
        hit += nxt[:,:,0,2]
        hit[0] += nxt[0,:,0,1]
        mass.fill(0)
        mass[:,:,1:,0] = nxt[:,:,:-1,0]
        mass[:,:,:,1] = nxt[:,:,:,1]
        mass[0,:,0,1] = 0
        mass[:,:,:-1,2] = nxt[:,:,1:,2]
    np.testing.assert_allclose(hit+mass.sum((2,3)),1,atol=1e-11,rtol=0)
    return hit


def trial():
    start = perf_counter()
    models = [r for s in range(11400,11432) for r in lock(s) if r[1]==0 and r[2]!='rematch']
    train = perf_counter()-start
    for L in (4,8,16,32):
        clock = perf_counter()
        p,t = reference(L)
        iid = passage(L,p,0)
        np.testing.assert_allclose(iid,t,atol=1e-10,rtol=0)
        persistent = passage(L,p,.6)
        cost = perf_counter()-clock
        for i,j in np.ndindex(t.shape):
            d = persistent[i,j]-iid[i,j]
            yield [L,j-4,i,iid[i,j],persistent[i,j],d*d/4,d*d/2,-1,'known','','',train,cost,0]
    x,joint = distribution(p,.5)
    for seed,_,name,params,model,*_ in models:
        clock = perf_counter()
        pred = predict(model,design(x,'learn',params))
        errors = [(joint*(pred[:,None]-y.ravel())**2).sum() for y in (iid,persistent)]
        yield [32,*(['']*6),seed,name,*errors,train,cost,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L k orientation iid persistent ambiguity frozen seed model iid_mse persistent_mse training_s reference_s readout_s'.split())
        out.writerows(trial())
