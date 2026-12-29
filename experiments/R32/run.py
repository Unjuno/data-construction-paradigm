import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R30.run import np,small,joint,world


def observations(e,n=1024,b=2):
    p,t = world(n)
    odd = 2*p*(1-p)
    def parity(q,m):
        return -np.expm1(m*np.log1p(-2*q))/2
    aligned = parity(e*odd,b//2)
    offset = odd+(1-2*odd)*parity(e*odd,b//2-1)
    iid = parity(odd,b//2)
    a = np.r_[iid,aligned]
    o = np.r_[iid,offset]
    m,l = 32*n//b,32*n//(b+1)
    mass = (joint(small(a,m),small(o,l))+joint(small(o,m),small(a,l)))/2
    return mass,np.r_[t[:8],parity(e*odd,n//2)]


def codes(mass):
    x,y = np.indices((4,4)).reshape(2,-1)
    both = ((x>0)&(y>0)).astype(int)
    for name,code in dict(full=4*x+y,total=x+y,both=both,augmented=2*(x+y)+both).items():
        labels,idx = np.unique(code,return_inverse=True)
        likelihood = np.zeros((len(labels),16))
        np.add.at(likelihood,idx,mass)
        yield name,likelihood


def decoder(m,t):
    return np.divide(m@t,m.sum(1),out=np.zeros(len(m)),where=m.sum(1)>0)


def loss(m,t,d):
    return (m*(d[:,None]-t)**2).sum()/len(t)


def trial():
    baseline = {}
    for i in range(101):
        mass,t = observations(i/100)
        for name,m in codes(mass):
            d = decoder(m,t)
            if i==0:
                baseline[name] = d
            yield i,name,loss(m,t,d),loss(m,t,baseline[name]),abs(m.sum(0)-1).max()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('percent code mse frozen residual'.split())
        out.writerows(trial())
