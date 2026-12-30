import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R194.run import np,train,states,enumeration

RHOS = (.3,.45,.6,.75,.9)


def risk(w,b,B,p,y):
    intercept = b@w[:3]
    contrib = np.repeat((B.T@w[3:]).reshape(2,10,-1)/2,2,axis=0)
    low = intercept+contrib.min(1).sum(0)
    high = intercept+contrib.max(1).sum(0)
    if low.min()<0 or high.max()>1:
        q,x = enumeration(b,B,p)
        return q@(np.clip(x@w,0,1)-y)**2,1
    mu = (p[:,:,None]*contrib).sum(1)
    variance = (p[:,:,None]*(contrib-mu[:,None])**2).sum((0,1))
    return variance+(intercept+mu.sum(0)-y)**2,0


def trial():
    start = perf_counter()
    w = train()[:,:2]
    for rho in RHOS:
        for d in range(1,6):
            for j,(b,B,p,y) in enumerate(states(32,rho,d)):
                loss,flag = risk(w,b,B,p,y)
                yield [rho,d,j,(j//2)%2,*loss,flag,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho spacing state law original averaged enumerated elapsed_s'.split())
        out.writerows(trial())
