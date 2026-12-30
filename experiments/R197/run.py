import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R195.run import np,train,states,risk,RHOS
from R194.run import MAP,path_laws
from numpy.polynomial import Polynomial


def response(w,rows,q,L):
    total = 0.
    for j,(b,B,p,y) in enumerate(rows):
        if (j//2)%2==0:
            p = p.copy()
            p[:2] = path_laws(.5+(j//4-4)/(8*L),q,3)[1][0]@MAP
        a,_ = risk(w,b,B,p,y)
        total += a[0]-a[1]
    return total/len(rows)


def interior(f,rho):
    return [z.real for z in f.roots() if abs(z.imag)<1e-9 and 0<z.real<rho]


from R194.run import table


def trial():
    start = perf_counter()
    w = train()[:,:2]
    setup = perf_counter()-start
    rho = .6
    prev = np.genfromtxt(Path(__file__).resolve().parents[1]/'R196/response.csv',delimiter=',',names=True)
    for L in (16,24,32,48):
        start = perf_counter()
        table(L,rho)
        cost = perf_counter()-start
        start = perf_counter()
        rows = list(states(L,rho,1))
        nodes = np.linspace(0,rho,5)
        values = [response(w,rows,q,L) for q in nodes]
        f = Polynomial(np.linalg.solve(np.vander(nodes,5,increasing=True),values))
        err = max(abs(f(q)-response(w,rows,q,L)) for q in [.09,.23,.49,rho**5])
        if L==32:
            ref = prev[prev['rho']==rho][0]
            err = max(err,max(abs(f.coef-[ref['c'+str(i)] for i in range(5)])))
        assert err<1e-10
        minimum = min(f.deriv()(q) for q in [0,rho,*interior(f.deriv(2),rho)])
        roots = interior(f,rho)
        yield [L,*f.coef,f(rho),minimum,len(roots),roots[0] if roots else -1,
               f(rho**5),err,setup,cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('scale c0 c1 c2 c3 c4 end minimum roots first spacing5 err setup_s target_s eval_s'.split())
        out.writerows(trial())
