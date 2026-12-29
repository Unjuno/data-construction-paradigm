"""DCP R04. python run.py > results.txt. All simulator units dimensionless."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from itertools import combinations
from time import perf_counter
import csv
start=perf_counter()
N=14336
worlds={'free':(1,0),'spring':(1,.008),'drag':(.85,.003)}
def simulate(drag,spring):
    rng=np.random.default_rng(3507)
    
    # Six equal-radius discs in a unit box. Independent scenes, shuffled grid starts.
    p=np.array([[x,y] for x in (.17,.5,.83) for y in (.25,.75)])
    p=p[rng.random((N,6)).argsort(1)]+rng.uniform(-.075,.075,(N,6,2))
    v=rng.uniform(-.018,.018,p.shape)
    mass=rng.uniform(.6,2,(N,6))
    temp=rng.random((N,6))
    elastic=rng.uniform(.5,1,(N,6))
    hit=np.zeros(N,bool)
    def advance():
        v[:]=drag*v+spring*(.5-p)
        p[:]+=v
        v[(p<.07)|(p>.93)]*=-1
        np.clip(p,.07,.93,out=p)
        for i,j in combinations(range(6),2):
            delta=p[:,j]-p[:,i]
            ix=np.flatnonzero((delta**2).sum(1)<.14**2)
            if not ix.size: continue
            d=delta[ix]
            length=np.linalg.norm(d,axis=1,keepdims=True)
            normal=d/length
            p[ix,i]-=.5*(.14-length)*normal
            p[ix,j]+=.5*(.14-length)*normal
            rel=((v[ix,j]-v[ix,i])*normal).sum(1)
            a,b=mass[ix,i],mass[ix,j]
            impulse=-(1+np.minimum(elastic[ix,i],elastic[ix,j]))*np.minimum(rel,0)/(1/a+1/b)
            v[ix,i]-=(impulse/a)[:,None]*normal
            v[ix,j]+=(impulse/b)[:,None]*normal
            q=.35*(temp[ix,j]-temp[ix,i])
            temp[ix,i]+=q
            temp[ix,j]-=q
            if i==0: hit[ix[rel<0]]=True
        np.clip(p,.07,.93,out=p)
    heat=temp.sum(1)
    for _ in range(16): advance()
    old=p.copy()
    for _ in range(4): advance()
    origin=p.copy()
    hit[:]=False
    def flat(z): return z.reshape(N,-1)
    P,Q=flat(p.copy()),flat(old)
    for _ in range(12): advance()
    assert np.allclose(heat,temp.sum(1))
    target=p[:,0]-origin[:,0]
    
    n=8192
    Y=(target/.15).astype('f')
    return P,Q,target,Y,hit
n=8192
from multiprocessing import Pool
def init(kind,seed):
    rng=np.random.default_rng(seed)
    def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
    if kind=='MLP':return [w(24,64),np.zeros(64),w(64,2),np.zeros(2)]
    if kind=='RNN':return [w(12,34),w(34,34),np.zeros(34),w(34,2),np.zeros(2)]
    return [w(12,14),w(2,14)*.2,w(14,42),w(14,14),w(14,24),np.zeros(24),w(24,14),w(28,2),np.zeros(2)]
def norm(x):
    z=x-x.mean(-1,keepdims=True)
    r=((z*z).mean(-1,keepdims=True)+1e-5)**(-.5)
    y=z*r
    return y,lambda g:r*(g-g.mean(-1,keepdims=True)-y*(g*y).mean(-1,keepdims=True))
def net(kind,p,x,y=None):
    B=len(x)
    def f(a):return a.reshape(2*B,-1)
    if kind=='MLP':
        w,b,h,c=p
        z=x.reshape(B,24)
        a=np.maximum(z@w+b,0)
        pred=a@h+c
        if y is None:return pred
        g=(pred-y)/B
        u=(g@h.T)*(a>0)
        return [z.T@u,u.sum(0),a.T@g,g.sum(0)]
    if kind=='RNN':
        w,r,b,h,c=p
        a=np.tanh(x[:,0]@w+b)
        z=np.tanh(x[:,1]@w+a@r+b)
        pred=z@h+c
        if y is None:return pred
        g=(pred-y)/B
        u=(g@h.T)*(1-z*z)
        v=(u@r.T)*(1-a*a)
        return [x[:,1].T@u+x[:,0].T@v,a.T@u,(u+v).sum(0),z.T@g,g.sum(0)]
    w,pos,qkv,o,l,b,h,out,c=p
    a=(f(x)@w).reshape(B,2,14)+pos
    z,bz=norm(a)
    q,k,v=np.split((f(z)@qkv).reshape(B,2,42),3,-1)
    scale=14**-.5
    t=q@k.transpose(0,2,1)*scale
    t=np.exp(t-t.max(-1,keepdims=True))
    att=t/t.sum(-1,keepdims=True)
    mix=f(att@v)
    d=a+(mix@o).reshape(a.shape)
    e,be=norm(d)
    u=np.maximum(f(e)@l+b,0)
    feat=(f(d)+u@h).reshape(B,28)
    pred=feat@out+c
    if y is None:return pred
    g=(pred-y)/B
    j=(g@out.T).reshape(a.shape)
    du=(f(j)@h.T)*(u>0)
    dd=j+be((du@l.T).reshape(a.shape))
    dm=(f(dd)@o.T).reshape(a.shape)
    ds=dm@v.transpose(0,2,1)
    ds=att*(ds-(ds*att).sum(-1,keepdims=True))*scale
    dqkv=f(np.concatenate([ds@k,ds.transpose(0,2,1)@q,att.transpose(0,2,1)@dm],-1))
    da=dd+bz((dqkv@qkv.T).reshape(a.shape))
    return [f(x).T@f(da),da.sum(0),f(z).T@dqkv,mix.T@f(dd),f(e).T@du,du.sum(0),u.T@f(j),feat.T@g,g.sum(0)]
kinds=['MLP','RNN','Transformer']
def verify():
    rng=np.random.default_rng(71)
    x=rng.normal(size=(7,2,12))
    y=rng.normal(size=(7,2))
    for kind in kinds:
        p=init(kind,0)
        def loss():return ((net(kind,p,x)-y)**2).sum()/14
        errors=[]
        for a,g in zip(p,net(kind,p,x,y)):
            v=rng.normal(size=a.shape)
            orig=a.copy()
            a[:]=orig+1e-6*v
            upper=loss()
            a[:]=orig-1e-6*v
            lower=loss()
            a[:]=orig
            errors.append(abs((upper-lower)/2e-6-(v*g).sum()))
        print(kind,sum(a.size for a in p),max(errors),flush=True)
        assert max(errors)<1e-5
def encode(P,Q):
    d=(P-Q)/.06
    channels={'raw':Q}
    for a in [.5,1.,1.5]:channels['linear'+str(a)]=a*P-Q
    for a in [.3,1.,3.]:channels['tanh'+str(a)]=np.tanh(a*d)
    for a in [.5,1.5,2.]:channels['power'+str(a)]=np.sign(d)*abs(d)**a
    for a in [.125,.5,1.]:channels['round'+str(a)]=np.round(d/a)*a
    for key,z in channels.items():
        X=np.stack([P,z],1)
        yield key,((X-X[:n].mean(0))/np.where(X[:n].std(0)>0,X[:n].std(0),1.)).astype('f')
def experiment(job):
    world,kind,s=job
    xs,Y,target=data[world]
    batches=np.random.default_rng(999+s).integers(n,size=(600,128))
    p=[a.astype('f') for a in init(kind,s)]
    initial=(p,[np.zeros_like(a) for a in p],[np.zeros_like(a) for a in p])
    def branch(state,key,t):
        X=xs[key]
        params,m,v=[[a.copy() for a in group] for group in state]
        for i in range(t-49,t+1):
            idx=batches[i-1]
            for a,j,k,g in zip(params,m,v,net(kind,params,X[idx],Y[idx])):
                j*=.9
                j+=.1*g
                k*=.999
                k+=.001*g*g
                a-=.002*(j/(1-.9**i))/(np.sqrt(k/(1-.999**i))+1e-8)
        def score(sl):
            return np.linalg.norm(net(kind,params,X[sl])*.15-target[sl],axis=1).mean()
        return (params,m,v),score(slice(n,10240)),score(slice(10240,None))
    dynamic=initial
    fixed=dict.fromkeys(xs,initial)
    rows=[]
    for t in range(50,601,50):
        f={k:branch(st,k,t) for k,st in fixed.items()}
        d=f if t==50 else {k:branch(dynamic,k,t) for k in xs}
        winner=min(d,key=lambda k:d[k][1])
        dynamic=d[winner][0]
        fixed={k:r[0] for k,r in f.items()}
        for k in xs:
            rows.append([world,kind,s,t,k,*f[k][1:],*d[k][1:],int(k==winner)])
    assert np.isfinite(np.array(rows)[:,5:9].astype(float)).all()
    return rows
if __name__=='__main__':
    verify()
    data={}
    for world,params in worlds.items():
        P,Q,target,Y,hit=simulate(*params)
        xs=dict(encode(P,Q))
        xs['off']=xs['raw'].copy()
        xs['off'][:,1]=0
        print(world,'round1 nonzero',np.count_nonzero(xs['round1.0'][:,1]),flush=True)
        data[world]=(xs,Y,target)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(7) as pool,open('scores.csv','w') as file:
        writer=csv.writer(file)
        writer.writerow('world model seed step key fixed_val fixed_test dynamic_val dynamic_test selected'.split())
        for i,rows in enumerate(pool.imap_unordered(experiment,[(w,k,s) for s in range(200,208) for w in worlds for k in kinds])):
            writer.writerows(rows)
            file.flush()
            print(i+1,perf_counter()-start,flush=True)
