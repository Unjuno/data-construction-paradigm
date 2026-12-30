import sys
import csv
from math import comb
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R367.run import np,combinations,GAPS,N,support,reward,TOTAL,DEN

def trial():
    with open(Path(__file__).resolve().parents[1]/'R367/counts.csv') as f:
        obs = list(csv.DictReader(f))
    layouts = list(combinations(range(N),4))
    k = np.array([[[len(support(g,s).intersection(z)) for s in range(N)] for g in GAPS] for z in layouts])
    for threshold in range(1,5):
        nums = np.array([sum(comb(n,j)*15**j*16**(4-n) for j in range(threshold,n+1)) for n in range(5)])
        scores = nums[k].sum(2)
        if threshold==2:
            assert np.array_equal(scores,[[reward(z,g) for g in GAPS] for z in layouts])
        if threshold==4:
            assert np.array_equal(scores,(k==4).sum(2)*15**4)
        best = scores==scores.max(0)
        totals = dict(full=0,hist=0)
        cache = {}
        for row in obs:
            a,b = int(row['n4']),int(row['n8'])
            if (a,b) not in cache:
                cache[a,b] = int((scores[:,0]*a + scores[:,1]*b).max())
            value = cache[a,b]
            if threshold==2:
                assert value==int(row['score'])
            totals[row['view']] += value
        yield [threshold,*best.sum(0),best.all(1).sum(),*scores.max(0),*totals.values(),TOTAL*DEN]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('threshold opt4 opt8 common max4 max8 full hist denominator'.split())
        out.writerows(trial())
