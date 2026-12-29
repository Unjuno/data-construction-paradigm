import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R25.run import world,channel,risk,np


def probs(p,b):
    assert b%2==0
    iid = (1-(1-2*p)**b)/2
    return np.r_[iid,np.zeros_like(p)],np.r_[iid,2*p*(1-p)]


def trial(n):
    p,t = world(n)
    for b in (2,4,8,16,32,64):
        q,z = probs(p,b)
        for mode in ('raw','four'):
            a,o,r = [channel(u,64*n//b,mode) for u in (q,z,(q+z)/2)]
            hidden = risk((a+o)/2,t)
            aligned = risk(a,t)
            supplied = (aligned+risk(o,t))/2
            assert hidden>=supplied-1e-11
            if b==2:
                assert hidden>=np.mean(t[:8]**2)/6-1e-11
            res = max(abs(v.sum(0)-1).max() for v in (a,o,r))
            yield n,b,mode,hidden,supplied,risk(r,t),aligned,res


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n b mode hidden supplied random aligned residual'.split())
        for n in (16,64,256,1024):
            out.writerows(trial(n))
