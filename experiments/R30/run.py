import csv
import sys
from pathlib import Path
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R26.run import world,probs,channel,risk,np


def small(q,m,r=.125):
    return np.vstack((binom.pmf(np.arange(3)[:,None],m,r*q),binom.sf(2,m,r*q)))


def joint(x,y):
    return (x[:,None,:]*y[None,:,:]).reshape(-1,x.shape[1])


def pooled(x,y,m,l):
    step = np.broadcast_to(np.eye(16),(len(y),16,16)).copy()
    j = np.arange(15)
    delta = .5*y[:,None]/(1+.05*j)
    step[:,j,j] -= delta
    step[:,j,j+1] = delta
    return np.einsum('ij,jik->kj',channel(x,m,'four'),np.linalg.matrix_power(step,l))


def designs(n,b):
    p,t = world(n)
    u,v = probs(p,b)
    x,y = np.r_[u,v],np.r_[v,u]
    m,l = 32*n//b,32*n//(b+1)
    yield 'original',2*m*b,channel(x,2*m,'four')
    yield 'same',b*(m+l),joint(small(x,m),small(x,l))
    yield 'shift',b*m+(b+1)*l,joint(small(x,m),small(y,l))
    yield 'pooled',b*m+(b+1)*l,pooled(x,y,m,l)


def assess(mass,t):
    mix = (mass[:,:16]+mass[:,16:])/2
    known = (risk(mix[:,:8],t[:8])+risk(mix[:,8:],t[8:]))/2
    return risk(mix,t),known,abs(mass.sum(0)-1).max()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n b design transitions mse known residual'.split())
        for n in (16,64,256,1024):
            for b in (2,4,8,16):
                for key,cost,mass in designs(n,b):
                    assert cost<=64*n
                    out.writerow([n,b,key,cost,*assess(mass,world(n)[1])])
