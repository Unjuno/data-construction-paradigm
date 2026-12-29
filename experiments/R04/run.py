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
    rng=np.random.default_rng(3407)
    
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
def train(arg):
    world,kind,key,s,final=arg
    X,Y,target=data[world,key]
    params=[a.astype('f') for a in init(kind,s)]
    m=[np.zeros_like(a) for a in params]
    v=[np.zeros_like(a) for a in params]
    sl=slice(10240,None) if final else slice(n,10240)
    rows=[]
    for t,idx in enumerate(np.random.default_rng(999+s).integers(n,size=(600 if final else 150,128)),1):
        for a,j,k,g in zip(params,m,v,net(kind,params,X[idx],Y[idx])):
            j*=.9
            j+=.1*g
            k*=.999
            k+=.001*g*g
            a-=.002*(j/(1-.9**t))/(np.sqrt(k/(1-.999**t))+1e-8)
        if t in [150,600]:
            err=np.linalg.norm(net(kind,params,X[sl])*.15-target[sl],axis=1)
            assert np.isfinite(err).all()
            rows.append([world,kind,key,s,t,err.mean()])
    return rows
if __name__=='__main__':
    verify()
    data={}
    for world,params in worlds.items():
        P,Q,target,Y,hit=simulate(*params)
        for key,X in encode(P,Q):data[world,key]=(X,Y,target)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(7) as pool:
        for final in [False,True]:
            jobs=[(w,k,key,s,final) for k in kinds for (w,key) in data for s in (range(100,105) if final else range(3))]
            results={}
            with open('test.csv' if final else 'search.csv','w') as file:
                writer=csv.writer(file)
                writer.writerow(['world','model','key','seed','step','error'])
                for rows in pool.imap_unordered(train,jobs):
                    writer.writerows(rows)
                    w,k,key,s,t,e=rows[-1]
                    results.setdefault((w,k),{}).setdefault(key,[]).append(e)
            chosen={}
            for pair,v in sorted(results.items()):
                ranking=sorted(v,key=lambda key:np.mean(v[key]) if not final else np.median(v[key]))
                print(pair,[(i,round(np.mean(v[i]) if not final else np.median(v[i]),6)) for i in ranking],flush=True)
                chosen[pair]=set(['raw','linear1.0',ranking[0]]+[min([i for i in ranking if i.startswith(fam)],key=ranking.index) for fam in ['linear','power','round','tanh']])
            print(len(jobs),perf_counter()-start,flush=True)
