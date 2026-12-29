"""DCP R03. python run.py > results.txt. All simulator units dimensionless."""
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
def train(matrix,seed,final=False):
    end=10240 if final else n
    sl=slice(end,None if final else 10240)
    test=target[sl]
    flag=hit[sl]
    z=np.concatenate([a*P+b*Q for a,b in matrix],1)
    x=((z-z[:n].mean(0))/z[:n].std(0)).astype('f')
    rows=[]
    r=np.random.default_rng(seed)
    init=[r.normal(0,np.sqrt(2/a),(a,b)).astype('f') for a,b in [(24,64),(64,2)]]
    batches=r.integers(n,size=(600,128))
    w,h=[z.copy() for z in init]
    b=np.zeros(64,'f')
    c=np.zeros(2,'f')
    params=[w,b,h,c]
    mom=[np.zeros_like(z) for z in params]
    sq=[np.zeros_like(z) for z in params]
    for t,idx in enumerate(batches if final else batches[:150],1):
        u=x[idx]
        a=activate(u@w+b)
        e=(a@h+c-Y[idx])/128
        back=(e@h.T)*((a>0) if model=="relu" else 1-a*a)
        for z,m,s,g in zip(params,mom,sq,[u.T@back,back.sum(0),a.T@e,e.sum(0)]):
            m*=.9
            m+=.1*g
            s*=.999
            s+=.001*g*g
            z-=.002*(m/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8)
        if t in ([150,600] if final else [150]):
            pred=(activate(x[sl]@w+b)@h+c)*.15
            err=np.linalg.norm(pred-test,axis=1)
            rows.append([seed,t,err.mean(),err[flag].mean(),err[~flag].mean()])
    return rows

data={k:simulate(*v) for k,v in worlds.items()}
rng=np.random.default_rng(71)
bank=[]
while len(bank)<64:
    theta=rng.uniform(-np.pi,np.pi,2)
    mat=np.column_stack((np.cos(theta),np.sin(theta)))
    if abs(np.linalg.det(mat))>.1: bank.append(mat)
models={'relu':lambda u:np.maximum(u,0),'tanh':np.tanh}
winners={}
with open('search.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['world','model','id','a','b','c','d','s0','s1','s2'])
    for world,(P,Q,target,Y,hit) in data.items():
        for model,activate in models.items():
            scores=[]
            for i,mat in enumerate(bank):
                losses=[train(mat,s)[-1][2] for s in range(3)]
                out.writerow([world,model,i,*mat.flatten(),*losses])
                scores.append(np.mean(losses))
            top=np.argsort(scores)[:5]
            winners[world,model]=int(top[0])
            print(world,model,top,bank[top[0]].flatten().round(3),flush=True)
groups={i:bank[i] for i in set(winners.values())}
groups.update(raw=np.eye(2),manual=np.array([[1,0],[.25,-.25]]))
with open('test.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['world','model','id','seed','step','distance','collision','no_collision'])
    for world,(P,Q,target,Y,hit) in data.items():
        for model,activate in models.items():
            for i,mat in groups.items():
                for s in range(100,110):
                    for row in train(mat,s,True):out.writerow([world,model,i,*row])
            print('tested',world,model,flush=True)
print('elapsed',perf_counter()-start)
