import sys
import csv
from time import perf_counter
from pathlib import Path
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R137.run import np,learn,matrix,predict,bank
from R136.run import references
from R133.run import population


def counts(prob,n):
    a = np.ones((len(prob),1,1))
    for i in range(n):
        out = np.zeros((len(prob),i+2,i+2))
        for h in (0,1):
            for k in (0,1):
                out[:,h:h+i+1,k:k+i+1] += prob[:,2*h+k,None,None]*a
        a = out
    return a


def distribution(laws,t,d,n):
    probs = laws@np.eye(4)[2*t.astype(int)+d]
    m = counts(probs,n)
    for axis,p in [(2,laws@t),(1,laws@d)]:
        exp = binom.pmf(np.arange(n+1),n,np.clip(p,0,1)[:,None])
        np.testing.assert_allclose(m.sum(axis),exp,atol=1e-12,rtol=0)
    return m.reshape(len(laws),-1)


def evaluate(m,y,pred=None):
    mass = m.sum(0)
    post = np.divide(m.T@y,mass[:,None],out=np.zeros((len(mass),2)),where=mass[:,None]>0)
    base = (np.square(y).sum()-mass@np.square(post).sum(1))/36
    if pred is None:
        return base,'',''
    extra = mass@np.square(pred-post).sum(1)/36
    direct = sum((m*np.square(pred[:,i]-y[:,i,None])).sum() for i in range(2))/36
    assert abs(direct-base-extra)<1e-11
    return base,extra,direct


def readout(n,arm,model):
    u,v = np.indices((n+1,n+1)).reshape(2,-1)/n
    f = np.column_stack([u,v])
    return np.column_stack([predict(model,matrix(np.tile([1,1/32,o/32],(len(f),1)),f,arm))
                            for o in (1,-1)])


def trial():
    start = perf_counter()
    locked = [r for s in range(13700,13732) for r in learn(s) if r[1] in ('joint','time','random')]
    replay = perf_counter()-start
    old = np.genfromtxt(Path(__file__).parents[1]/'R137/joint.csv',delimiter=',',names=True,dtype=None,encoding='utf8',usecols=(0,1,2))
    y = references(32).transpose(0,2,1).reshape(18,2)
    laws = population(32)
    for seed,arm,mask,model,*_ in locked:
        start = perf_counter()
        base,f,target = bank(seed,32,mask)
        r, = old[(old['seed']==seed)&(old['arm']==arm)]
        assert abs(np.mean((predict(model,matrix(base,f,arm))-target)**2)-r['mse'])<1e-12
        partner = mask[{'time':0,'joint':1,'random':2}[arm]]
        for n in (16,64):
            m = distribution(laws,mask[0],partner,n)
            pred = readout(n,arm,model) if n==16 and arm!='random' else None
            yield [seed,arm,n,*evaluate(m,y,pred),replay,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm views bayes excess total training_s cumulative_s'.split())
        out.writerows(trial())
