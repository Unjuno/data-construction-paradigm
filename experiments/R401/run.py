import sys
import csv
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R400.run import laws,np,BLOCK,DEN
from R393.run import layouts,policy


def trial():
    values = {j:v for j,p,v in laws()}
    lookup = {z:i for i,z in enumerate(layouts)}
    perm = [lookup[((z<<8)|(z>>8))&65535] for z in layouts]
    for v in values.values():
        assert np.array_equal(v+v[:,perm],2*values[4])
    for name,code in [('nested',policy()),('full',[1<<i for i in range(7)])]:
        for m in code:
            a,b = [BLOCK[m]@values[j] for j in (4,8)]
            ties = np.flatnonzero(a==a.max())
            k = ties[b[ties].argmax()]
            cross = [(F(int(a[k]-a[i]),int(a[k]-a[i]+b[i]-b[k])),i)
                     for i in np.flatnonzero(b>b[k])]
            boundary,i = min(cross,default=(F(1),k))
            for j,v in values.items():
                scores = BLOCK[m]@v
                loss = int(scores.max()-scores[k])
                assert scores[k]==scores[ties].max()
                assert (loss>0)==(F(j-4,4)>boundary)
                yield [name,m,j,layouts[k],layouts[i],len(cross),boundary,loss,16*DEN]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('code mask j initial competitor candidates boundary loss denominator'.split())
        out.writerows(trial())
