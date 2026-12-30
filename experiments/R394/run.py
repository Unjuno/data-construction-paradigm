import csv
import sys
from fractions import Fraction as F
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R393.run import policy,scan,np,BLOCK,layouts


def trial():
    start,end = scan(0)[3],scan(16)[3]
    with open(root/'R393/exact.csv') as f:
        old = {(r['code'],int(r['mask']),int(r['h'])):r for r in csv.DictReader(f)}
    for name,code in [('nested',policy()),('full',[1<<j for j in range(7)])]:
        for m in code:
            u,v = BLOCK[m]@start,BLOCK[m]@end
            tied = np.flatnonzero(u==u.max())
            j = tied[v[tied].argmax()]
            candidates = [(F(int(u[j]-u[i]),int(u[j]-u[i]+v[i]-v[j])),i)
                          for i in np.flatnonzero(v>v[j])]
            onset,i = min(candidates,default=(F(1),j))
            for h in range(17):
                value = (16-h)*u+h*v
                r = old[name,m,h]
                assert value.max()==16*int(r['best']) and value[j]==16*int(r['lex'])
                assert (value[j]<value.max())==(F(h,16)>onset)
            yield [name,m,len(tied),layouts[j],layouts[i],int(u[j]-u[i]),int(v[i]-v[j]),onset,len(candidates)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('code mask ties original competitor deficit advantage onset candidates'.split())
        out.writerows(trial())
