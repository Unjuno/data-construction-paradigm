from itertools import product
from run import table,np,decoders,score,ERRORS
from R54.run import world,history

B = 6
p,t = world(4)
tab = dict(table(4,B,3))
for lead in (2,4):
    paths = history(3,lead)
    q = decoders(tab,paths)['integrated']
    total = 0
    for path in product(range(3),repeat=B):
        w = np.ones(9)
        for j in path:
            w *= ((1-p)**2,2*p*(1-p),p*p)[j]
        for reports in product((0,1),repeat=path[:3].count(1)):
            h = k = 0
            for d in range(1,4):
                if path[d-1]==1:
                    k += 2*reports[h]-1
                    h += 1
                if abs(k)>=lead:
                    break
            z = np.ones((2,len(ERRORS)))
            for v in reports[:h]:
                z *= np.array([1-ERRORS,ERRORS]) if v else np.array([ERRORS,1-ERRORS])
            y = z.mean(1)
            assert abs(y[0]/y.sum()-q[d,h,k])<1e-12
            j = sum(path[:B-d])
            drift = p**j*(1-p)**(2*(B-d)-j)
            pred = (y@t@drift)/(y.sum()*drift.sum())
            total += (w*y[:,None]*(t-pred)**2).mean()/2**(len(reports)-h)
    assert abs(total-np.mean([score(tab,paths,e,q) for e in ERRORS]))<1e-12
