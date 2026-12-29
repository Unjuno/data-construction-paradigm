"""DCP R02. python run.py > results.txt. All simulator units dimensionless."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from itertools import combinations
from time import perf_counter
import csv
start=perf_counter()
N=14336
rng=np.random.default_rng(20261229)
# Six equal-radius discs in a unit box. Independent scenes, shuffled grid starts.
p=np.array([[x,y] for x in (.17,.5,.83) for y in (.25,.75)])
p=p[rng.random((N,6)).argsort(1)]+rng.uniform(-.075,.075,(N,6,2))
v=rng.uniform(-.018,.018,p.shape)
mass=rng.uniform(.6,2,(N,6))
temp=rng.random((N,6))
elastic=rng.uniform(.5,1,(N,6))
hit=np.zeros(N,bool)
def advance():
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
        a=np.maximum(u@w+b,0)
        e=(a@h+c-Y[idx])/128
        back=(e@h.T)*(a>0)
        for z,m,s,g in zip(params,mom,sq,[u.T@back,back.sum(0),a.T@e,e.sum(0)]):
            m*=.9
            m+=.1*g
            s*=.999
            s+=.001*g*g
            z-=.002*(m/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8)
        if t in [25,50,100,150,200,400,600]:
            pred=(np.maximum(x[sl]@w+b,0)@h+c)*.15
            err=np.linalg.norm(pred-test,axis=1)
            rows.append([seed,t,err.mean(),err[flag].mean(),err[~flag].mean()])
    return rows

# Blind search over two independent unit rows. No prescribed signs or coefficients.
rng=np.random.default_rng(7)
pool=[]
with open('search.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['generation','a','b','c','d','validation'])
    for generation in range(5):
        parents=sorted(pool,key=lambda item:item[0])[:4]
        for j in range(16):
            while True:
                angles=rng.uniform(-np.pi,np.pi,2)
                if parents:
                    angles=parents[j%4][1]+rng.normal(size=2)*.4**generation
                mat=np.column_stack((np.cos(angles),np.sin(angles)))
                if abs(np.linalg.det(mat))>.1: break
            score=np.mean([train(mat,s)[-1][2] for s in range(2)])
            pool.append((score,angles,mat))
            writer.writerow([generation,*mat.ravel(),score])
        print('best validation',generation,min(x[0] for x in pool),flush=True)
winner=min(pool,key=lambda item:item[0])[2]
print('winner rows [current,past]',winner,'search elapsed',perf_counter()-start)
groups={'original':np.eye(2),'winner':winner,'manual':[[1,0],[.25,-.25]],'first_random':pool[0][2]}
scores={}
with open('curves.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['mode','seed','step','distance','collision','no_collision'])
    for name,matrix in groups.items():
        rows=[]
        for seed in range(100,110):
            curve=train(matrix,seed,True)
            writer.writerows([[name,*row] for row in curve])
            rows.append(curve)
        scores[name]=np.array(rows)[:,:,2:]
        print(name,'median curve',np.median(scores[name][:,:,0],0),'final subgroups',np.median(scores[name][:,-1,1:],0))
for name in groups:
    e=scores[name][:,-1,0]
    gain=100*(1-e/scores['original'][:,-1,0])
    print(name,'range',min(e),max(e),'gain min median max',min(gain),np.median(gain),max(gain))
print('test hits',hit[10240:].sum(),'seconds',perf_counter()-start)
