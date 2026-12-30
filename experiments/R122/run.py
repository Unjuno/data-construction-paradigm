from pathlib import Path
from time import perf_counter
import sys
import csv
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R119.run import np,MASKS,likelihood,equality


def states(L=32):
    path = Path(__file__).parents[1]/'R117/persistence.csv'
    data = np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')
    rows = data[(data['model']=='known')&(data['L']==L)]
    assert (rows['k']==np.tile(np.arange(-4,5),2)).all()
    hits = np.stack([rows[k].reshape(2,9) for k in ('iid','persistent')],axis=-1)
    probs = np.vstack([likelihood(.5+k/(8*L)).reshape(2,9) for k in range(-4,5)])
    labels = np.column_stack([hits.reshape(2,18).T,np.repeat(np.arange(-4,5),2),np.tile([0,1],9)])
    return probs,labels


def risk(joint,y):
    mass = joint.sum(0)
    pred = np.divide(joint.T@y,mass[:,None],out=np.zeros((len(mass),y.shape[1])),where=mass[:,None]>0)
    return ((joint.sum(1)@(y*y))-(mass@(pred*pred)))/len(y)


def evaluate(prob,n,y):
    m = binom.pmf(np.arange(n+1),n,prob[:,None])
    np.testing.assert_allclose(m.sum(1),1,atol=1e-12,rtol=0)
    return m,risk(m,y)


def trial():
    p,y = states()
    old = np.genfromtxt(Path(__file__).parents[1]/'R118/linked.csv',delimiter=',',names=True)
    for n in (1,8,64,256):
        start = perf_counter()
        for i,mask in enumerate(MASKS):
            m,r = evaluate(p@mask,n,y)
            if i==equality() and n<=64:
                known = np.mean([risk(m[j:j+2],y[j:j+2])[:2] for j in range(0,18,2)])
                assert abs(known-old['bit'][old['n']==n].mean())<1e-12
            if i%16==0 or i==equality():
                np.testing.assert_allclose(r,evaluate(p@(1-mask),n,y)[1],atol=1e-11,rtol=0)
            yield [n,i+1,int(i==equality()),r[:2].mean(),*r[2:],y[:,:2].var(0).mean(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n id equality hit drift law prior cumulative_s'.split())
        out.writerows(trial())
