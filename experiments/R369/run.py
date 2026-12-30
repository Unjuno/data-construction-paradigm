import csv
import sys
from fractions import Fraction
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R368.run import np,combinations,GAPS,N,support,comb,TOTAL,DEN


def trial():
    groups = {}
    with open(root/'R367/counts.csv') as f:
        for row in csv.DictReader(f):
            if row['view']=='full':
                a,b = int(row['n4']),int(row['n8'])
                key = Fraction(a,a+b)
                groups.setdefault(key,np.zeros(2,dtype=np.int64))[:] += [a,b]
    probs = sorted(groups)
    counts = np.stack([groups[p] for p in probs])
    assert counts.sum()==TOTAL
    with open(root/'R368/thresholds.csv') as f:
        ref = np.array([int(r['full']) for r in csv.DictReader(f)])
    k = np.array([[[len(support(g,s).intersection(z)) for s in range(N)] for g in GAPS]
                  for z in combinations(range(N),4)])
    tails = np.array([[sum(comb(n,j)*15**j*16**(4-n) for j in range(t,n+1)) for n in range(5)]
                      for t in range(1,5)])
    rewards = tails[:,k].sum(-1)
    size = len(probs)
    for m in range(1,size+1):
        for cuts in combinations(range(1,size),m-1):
            loss = ref.copy()
            for group in np.split(counts,cuts):
                loss -= (rewards@group.sum(0)).max(1)
            assert (loss>=0).all()
            if m==size:
                assert not loss.any()
            is_map = cuts==(sum(p<Fraction(1,2) for p in probs),)
            yield [m,'|'.join(map(str,probs)),'|'.join(map(str,cuts)),int(is_map),*loss,TOTAL*DEN]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('symbols posterior cuts map loss1 loss2 loss3 loss4 denominator'.split())
        out.writerows(trial())
