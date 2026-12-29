"""DCP R01. python run.py > results.txt. All simulator units dimensionless."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from itertools import combinations
from time import perf_counter
import csv
start=perf_counter()
N=12288
rng=np.random.default_rng(42)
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
P,V,D=map(flat,(p.copy(),v.copy(),(p-old)/4))
quant=lambda z:np.round(z*8)/8
# Each input has 24 scalars. Same channel ordering for every scene.
groups={'repeat':(P,P),'coarse':(P,quant(P)),'history':(P,flat(old)),
        'velocity':(P,V),'difference':(P,D),'coarse_velocity':(quant(P),V),
        'rotated':(P,V.reshape(N,6,2)@np.array([[1.,1.],[-1.,1.]])/np.sqrt(2))}
assert np.allclose(P-4*D,flat(old))
for _ in range(12): advance()
assert np.allclose(heat,temp.sum(1))
target=p[:,0]-origin[:,0]
print('train/test hits',hit[:8192].mean(),hit[8192:].mean(),'simulation seconds',perf_counter()-start,flush=True)
# Fixed test scenes. Scalar MSE training, Euclidean distance evaluation.
n=8192
test=target[n:]
flag=hit[n:]
Y=(target/.15).astype('f')
print('persistence',np.linalg.norm(test,axis=1).mean(),'linear',np.linalg.norm(test-12*V[n:,:2],axis=1).mean())
X={}
for name,(first,second) in groups.items():
    z=np.column_stack((first,flat(second)))
    X[name]=((z-z[:n].mean(0))/z[:n].std(0)).astype('f')
rows=[]
for seed in range(10):
    r=np.random.default_rng(seed)
    init=[r.normal(0,np.sqrt(2/a),(a,b)).astype('f') for a,b in [(24,64),(64,2)]]
    batches=r.integers(n,size=(600,128))
    for name in r.permutation(list(X)):
        x=X[name]
        w,h=[z.copy() for z in init]
        b=np.zeros(64,'f')
        c=np.zeros(2,'f')
        params=[w,b,h,c]
        mom=[np.zeros_like(z) for z in params]
        sq=[np.zeros_like(z) for z in params]
        for t,idx in enumerate(batches,1):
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
            if t in [25,50,100,200,400,600]:
                pred=(np.maximum(x[n:]@w+b,0)@h+c)*.15
                err=np.linalg.norm(pred-test,axis=1)
                rows.append([seed,name,t,err.mean(),err[flag].mean(),err[~flag].mean()])
with open('curves.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['seed','input','updates','mean_distance','collision','no_collision'])
    writer.writerows(rows)
for name in X:
    z=np.array([line[3:] for line in rows if line[1]==name]).reshape(10,6,3)
    print(name,'median curve',np.median(z[:,:,0],0).round(5),'final range',z[:,-1,0].min(),z[:,-1,0].max(),'subgroups',np.median(z[:,-1,1:],0))
print('total seconds',perf_counter()-start)
