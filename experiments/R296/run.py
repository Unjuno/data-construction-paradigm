import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R294.run import mp,kl,binom


def rates(k,L,flag):
    u = mp.log(2)*max(0,2*k-L)/L
    base = mp.power(2,-k)*(1 if flag else mp.mpf('.75'))
    return base*mp.exp(u),base*mp.exp(-u)


def trial():
    for L in (32,64,128,256,512,1024):
        H = 2**L
        gap = mp.mpf('.75')*(mp.exp(H*mp.log1p(-mp.mpf('.5')/H))-
                              mp.exp(H*mp.log1p(-mp.mpf(2)/H)))
        scale = 2**(L//2)*L**2
        for flag in (0,1):
            records = []
            for k in range(4,L+1):
                p,q = rates(k,L,flag)
                if 2*k<=L:
                    assert p==q
                x,y = scale*kl(p,q),scale*kl(q,p)
                assert 0<=min(x,y)<=max(x,y)<144
                records.append((x,y,k))
            x,_,k = max(records)
            y,j = max((v,i) for _,v,i in records)
            risks = []
            if L==32:
                p,q = rates(k,L,flag)
                b = mp.log1p(-q)-mp.log1p(-p)
                for n in (L**4,scale):
                    cut = int(n*b/(mp.log(p/q)+b))
                    risks.append(float(gap)/2*(binom.cdf(cut,n,float(p))+binom.sf(cut,n,float(q))))
            else:
                risks = [None,None]
            yield [L,flag,k,x,j,y,gap,*risks]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L flag k forward j reverse gap quartic matched'.split())
        out.writerows(trial())
