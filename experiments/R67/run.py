import sys
import csv
from pathlib import Path
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R66.run import TEST,np
from R59.run import ERRORS


def likelihood(depth):
    p = .5+np.arange(-4,5)/256
    h,k = np.array([(h,2*i-h) for h in range(depth+1) for i in range(h+1)]).T
    hits = binom.pmf(h[:,None],depth,2*p*(1-p)).mean(1)
    def cond(rates):
        up = np.r_[rates,1-rates]
        return binom.pmf(((h+k)//2)[:,None],h[:,None],up).mean(1)
    return h,k,hits[:,None]*np.column_stack((cond(ERRORS),cond(ERRORS.mean())))


def info(a):
    return (a*np.log2(a/a.mean(1,keepdims=True))).sum()/a.shape[1]


def trial(depth):
    h,k,w = likelihood(depth)
    for name,index in dict(joint=np.arange(len(h)),lead=k,absolute=abs(k),count=h,sign=np.sign(k)).items():
        codes,idx = np.unique(index,return_inverse=True)
        m = np.zeros((len(codes),2))
        np.add.at(m,idx,w)
        same = m@m.T/2
        switch = m@m[:,::-1].T/2
        pairs = np.stack([((1-r)*same+r*switch).ravel() for r in TEST],1)
        single = np.repeat(m.mean(1)[:,None],len(TEST),axis=1)
        res = max(abs(a.sum(0)-1).max() for a in (m,single,pairs))
        yield depth,name,len(codes),info(m),info(single),info(pairs),res


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth summary states mechanism one_hazard two_hazard residual'.split())
        for n in (2,4,8,16,32):
            out.writerows(trial(n))
