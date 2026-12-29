from itertools import product
from run import np,table,mismatch
from R54.run import world,history

p,t = world(4)
B,cap = 6,3
tab = dict(table(4,B,cap))
for lead in (1,2,4):
    for e,est in ((.2,.05),(.5,0),(.01,.5)):
        total = 0.
        for path in product(range(3),repeat=B):
            w = np.ones(9)
            for j in path:
                w *= ((1-p)**2,2*p*(1-p),p*p)[j]
            for reports in product((0,1),repeat=path[:cap].count(1)):
                k = h = 0
                for d in range(1,cap+1):
                    if path[d-1]==1:
                        k += 2*reports[h]-1
                        h += 1
                    if abs(k)>=lead:
                        break
                # Sum over unused reports, with their full true probabilities.
                u = sum(reports)
                v = len(reports)-u
                likelihood = np.array([(1-e)**u*e**v,e**u*(1-e)**v])
                j = sum(path[:B-d])
                mass = p**j*(1-p)**(2*(B-d)-j)
                mu = t@mass/mass.sum()
                if est==0:
                    q = .5 if k==0 else float(k>0)
                else:
                    q = 1/(1+(est/(1-est))**k)
                pred = q*mu[0]+(1-q)*mu[1]
                total += (likelihood[:,None]*w*(t-pred)**2).mean()
        assert abs(total-mismatch(tab,history(cap,lead),e,est))<1e-12
