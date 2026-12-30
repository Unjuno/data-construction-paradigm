import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R37.run import targets,world,np
from R34.run import small,joint,select,risks


def mass_for(m,l):
    p,_ = world(1024)
    q = 2*p*(1-p)
    a,b = np.r_[q,.1*q],np.r_[q,q]
    return np.hstack((joint(small(a,m),small(b,l)),joint(small(b,m),small(a,l))))


def trial(m,l):
    mass = mass_for(m,l)
    assert 2*m+3*l<=65536
    mix = (mass[:,:16]+mass[:,16:])/2
    for name,src in [('shared',mass),('independent',mix)]:
        start = perf_counter()
        masks,score,best = select(src)
        wins = np.flatnonzero(score>=score[best]-1e-12)
        duration = perf_counter()-start
        for i in wins:
            errors = [risks(masks[i:i+1],mass,t)[0]/t.var() for t in targets().values()]
            yield m,l,2*m+3*l,name,2*(i+1),score[i],duration,*errors


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['m','l','cost','pairing','mask','mi','seconds',*targets()])
        for m in (13107,10922,8737):
            out.writerows(trial(m,21844-m))
