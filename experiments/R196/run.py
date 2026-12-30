import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R195.run import np,train,states,risk,RHOS
from R194.run import MAP,path_laws
from numpy.polynomial import Polynomial


def response(w,rows,q):
    total = 0.
    for j,(b,B,p,y) in enumerate(rows):
        if (j//2)%2==0:
            p = p.copy()
            p[:2] = path_laws(.5+(j//4-4)/256,q,3)[1][0]@MAP
        a,_ = risk(w,b,B,p,y)
        total += a[0]-a[1]
    return total/len(rows)


def interior(f,rho):
    return [z.real for z in f.roots() if abs(z.imag)<1e-9 and 0<z.real<rho]


def trial():
    start = perf_counter()
    w = train()[:,:2]
    prior = np.genfromtxt(Path(__file__).resolve().parents[1]/'R195/boundary.csv',delimiter=',',names=True)
    for rho in RHOS:
        rows = list(states(32,rho,1))
        nodes = np.linspace(0,rho,5)
        values = [response(w,rows,q) for q in nodes]
        f = Polynomial(np.linalg.solve(np.vander(nodes,5,increasing=True),values))
        check = prior[prior['rho']==rho]
        expected = (check['original']-check['averaged']).reshape(5,36).mean(1)
        err = max(abs(f(rho**np.arange(1,6))-expected))
        for q in rho*np.array([.113,.407,.829]):
            err = max(err,abs(f(q)-response(w,rows,q)))
        assert err<1e-10
        extrema = [0,rho,*interior(f.deriv(2),rho)]
        minimum = min(f.deriv()(x) for x in extrema)
        roots = interior(f,rho)
        yield [rho,*f.coef,f(rho),minimum,len(roots),*(roots+[-1.]*(4-len(roots))),err,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho c0 c1 c2 c3 c4 end minimum roots q1 q2 q3 q4 err elapsed_s'.split())
        out.writerows(trial())
