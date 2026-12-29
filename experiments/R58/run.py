import csv
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R56.run import np,policies,table,evaluate,posterior

ERRORS = .05+.9*np.arange(6)/10


def likelihood(h,k,e):
    u = (h+k)//2
    return (1-e)**u*e**(h-u),e**u*(1-e)**(h-u)


def decoders(tab,paths,grid=ERRORS):
    by_lead = defaultdict(lambda:np.zeros(2))
    full = {}
    for key,count in paths.items():
        d,h,k = key
        pair = np.mean(likelihood(h,k,grid),axis=1)
        full[key] = pair[0]/pair.sum()
        by_lead[k] += count*tab[d,h][0].mean()*pair
    return dict(integrated=full,
                lead_only={key:by_lead[key[2]][0]/by_lead[key[2]].sum() for key in paths},
                low={key:posterior(key[2],.05) for key in paths},
                mean={key:posterior(key[2],grid.mean()) for key in paths})


def score(tab,paths,e,q):
    result = 0.
    for key,count in paths.items():
        d,h,k = key
        a,b = likelihood(h,k,e)
        _,base,scale = tab[d,h]
        result += count/2*((a+b)*base+scale*(a*(1-q[key])**2+b*q[key]**2))
    return result


def trial():
    tab = dict(table(32,8192,8))
    for name in ('fixed8','lead2','fixed0'):
        paths = policies()[name]
        dec = decoders(tab,paths)
        for e in ERRORS:
            best,probes,res = evaluate(tab,paths,e)
            assert res<1e-9
            for method,q in dec.items():
                value = score(tab,paths,e,q)
                assert value>=best-1e-12
                yield name,method,e,value,best,probes,2*(8192-probes)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy decoder e mse oracle probes transitions'.split())
        out.writerows(trial())
