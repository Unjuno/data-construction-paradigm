import sys
from pathlib import Path
from time import perf_counter
import csv
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R144.run import np,lock,views,features,laws,references,design,predict
from R118.run import histogram
from scipy.stats import binom


def joint(v,t,d,counts,mult):
    p = v@np.eye(4)[2*t+d]
    mass = mult[None,:]*np.prod(p[:,None,:]**counts[None,:,:],axis=2)
    np.testing.assert_allclose(mass.sum(1),1,atol=1e-12,rtol=0)
    for bit,idx in [(t,counts[:,2]+counts[:,3]),(d,counts[:,1]+counts[:,3])]:
        marginal = mass@np.eye(17)[idx]
        expected = binom.pmf(np.arange(17),16,np.clip(v@bit,0,1)[:,None])
        np.testing.assert_allclose(marginal,expected,atol=1e-12,rtol=0)
    return mass/18,p


def inputs(counts,o):
    base = np.tile([1,1/32,o/32],(len(counts),1))
    f = np.column_stack([counts[:,2]+counts[:,3],counts[:,1]+counts[:,3]])/16
    return design(base,f,counts[:,3:]/16,0,1)


def losses(m,y,pred,aligned=None):
    mass = m.sum(0)
    post = np.divide(y@m,mass,out=np.full_like(mass,y.mean()),where=mass>0)
    base = (m*(y[:,None]-post)**2).sum()
    total = (m*(y[:,None]-pred)**2).sum()
    assert abs(base+mass@(pred-post)**2-total)<1e-12
    if aligned is None:
        aligned = post
    return post,np.array([total,base,total-base,mass@(aligned-post)**2])


def trial():
    start = perf_counter()
    locked = [r for s in range(14400,14432) for r in lock(s) if r[1]=='local' and r[3]]
    setup = perf_counter()-start
    old = np.genfromtxt(root/'R144/phases.csv',delimiter=',',names=True,dtype=None,encoding='utf8',usecols=(0,1,2,3))
    ref = references(32)
    counts,mult = histogram(16,4)
    tables = [laws(32,o) for o in (1,-1)]
    for seed,_,_,_,masks,model,*_ in locked:
        start = perf_counter()
        x,b,(_,k,o,mode) = views(seed)
        for phase,ids in enumerate(x):
            pred = predict(model,design(b,*features(ids,masks),0,1))
            saved, = old[(old['seed']==seed)&(old['arm']=='local')&(old['phase']==phase)]
            assert abs(np.mean((pred-ref[k+4,(o<0).astype(int),mode])**2)-saved['mse'])<1e-12
        metrics = np.zeros((2,4))
        tv = missing = 0.
        for i,v in enumerate(tables):
            pred = predict(model,inputs(counts,1-2*i))
            y = ref[:,i,:].reshape(-1)
            a,p = joint(v[0],*masks[:2],counts,mult)
            z,q = joint(v[1],*masks[:2],counts,mult)
            post,m = losses(a,y,pred)
            metrics[0] += m/2
            metrics[1] += losses(z,y,pred,post)[1]/2
            tv += abs(p-q).sum(1).mean()/4
            missing += z[:,a.sum(0)==0].sum()/2
        yield seed,*metrics.ravel(),tv,missing,setup,perf_counter()-start


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed aligned base0 excess0 cross0 shifted base1 excess1 cross1 tv missing training_s audit_s'.split())
        out.writerows(trial())
