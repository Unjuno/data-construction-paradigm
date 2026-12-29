import csv
import sys
from pathlib import Path
from time import perf_counter
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R131.run import np,path_laws
from R118.run import histogram,residual

MASKS = (np.arange(1,8)[:,None]>>np.arange(3,-1,-1))&1


def flags(p,rho):
    seq,v,_ = path_laws(p,rho,3)
    a,b,c = seq.T
    idx = 2*(a==b)+(b==c)
    prob = v@np.eye(4)[idx]
    np.testing.assert_allclose(prob.sum(1),1,atol=1e-13,rtol=0)
    return prob@MASKS.T,.5*abs(v[0]-v[1]).sum()


def population():
    vals = np.vstack([flags(.5+k/64,.6)[0] for k in range(-4,5)])
    return vals.var(0)


def trial():
    clock = perf_counter()
    cov = population()
    choice = cov.argmax()
    search = perf_counter()-clock
    ref = np.genfromtxt(root/'R131/matched.csv',delimiter=',',names=True)
    hist = histogram(16,2)
    start = perf_counter()
    for L in (4,8,16,32):
        for rho in (.3,.6):
            for k in range(-4,5):
                rows = ref[(ref['L']==L)&(ref['rho']==rho)&(ref['k']==k)]
                m,tv = flags(.5+k/(8*L),rho)
                delta = abs(m[0]-m[1])
                np.testing.assert_allclose(tv,rows['tv'],atol=1e-13,rtol=0)
                np.testing.assert_allclose(m[:,0],[rows['triple_local'][0],rows['triple_global'][0]],atol=1e-13,rtol=0)
                amb = rows['ambiguity'].mean()
                for i,x in enumerate(m.T):
                    loss = amb*residual(hist,np.column_stack([x,1-x]))
                    yield [L,rho,k,i+1,cov[i],int(i==choice),tv,delta[i],amb,loss,search,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L rho k mask covariance chosen full_tv tv ambiguity mse search_s audit_s'.split())
        out.writerows(trial())
