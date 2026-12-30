import csv
import sys
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R275.run import coefficients,DEN

RATES = (F(1,4),F(1,2),F(13,25),F(3,4),F(1))


def channels(r,blocks):
    w = ((1-r)**2,r*(1-r)/4,r*(1-r)/4,r*r/16)
    ends = defaultdict(list)
    for key,block in blocks:
        ends[key].append(tuple(sum(i*j for i,j in zip(w,col))/DEN for col in zip(*block)))
    full = [v for group in ends.values() for v in group]
    short = [tuple(map(sum,zip(*vs))) for vs in ends.values()]
    for rows in (short,full):
        assert list(map(sum,zip(*rows)))==[1,1]
    return {4:short,6:full}


def policy(actions):
    @lru_cache(None)
    def solve(left,a=F(1),b=F(1)):
        options = [(abs(a-b)/2,F(0),0)]
        for size,rows in actions.items():
            if size<=left:
                children = [solve(left-size,a*x,b*y) for x,y in rows]
                value = sum(v for v,_,_ in children)
                cost = size*(a+b)/2+sum(c for _,c,_ in children)
                options.append((value,cost,size))
        return max(options,key=lambda t:(t[0],-t[1],-t[2]))
    return solve


def fixed(schedule,actions,a=F(1),b=F(1)):
    if not schedule:
        return abs(a-b)/2
    return sum(fixed(schedule[1:],actions,a*x,b*y) for x,y in actions[schedule[0]])


def trial():
    blocks = list(coefficients())
    with open(Path(__file__).resolve().parents[1]/'R275/adaptive2.csv') as f:
        old = list(csv.DictReader(f))
    for r in RATES:
        action = channels(r,blocks)
        value,cost,root = policy(action)(12)
        scores = [fixed(s,action) for s in ((4,4,4),(6,6),(4,6))]
        rows = [row for row in old if F(row['rate'])==r]
        assert scores[:2]==[sum(F(row[k]) for row in rows) for k in ('extra','middle')]
        buffered = sum(max(F(row['extra']),F(row['middle'])) for row in rows)
        assert value>=max(scores) and cost<=12
        yield [r,root,cost,value,*scores,buffered]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate root cost causal endpoints full mixed buffered'.split())
        out.writerows(trial())
