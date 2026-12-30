import csv
import sys
from pathlib import Path
from fractions import Fraction as F
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R374.run import cases,np


def brier(code,counts):
    risk = F(0)
    for mask in code:
        a,b = map(int,sum(c for j,c in enumerate(counts) if mask>>j&1))
        risk += F(a*b,a+b)
    return risk/int(counts.sum())


def trial():
    with open(root/'R374/folds.csv') as f:
        rows = csv.DictReader(f)
        for (a,b,k),counts,codes,sizes,loss in cases():
            weighted = counts*[k,8-k]
            for t in range(4):
                row = next(rows)
                assert [int(row[j]) for j in ('a','b','eighths','held')]==[a,b,k,t+1]
                ok = np.delete(loss,t,axis=1).sum(1)==0
                ids = sorted(np.flatnonzero(ok & (sizes==sizes[ok].min())),key=lambda i:sorted(codes[i]))
                assert row['codes']=='|'.join('.'.join(map(str,sorted(codes[i]))) for i in ids)
                risk = [brier(codes[i],weighted) for i in ids]
                low,high = risk.index(min(risk)),risk.index(max(risk))
                vals = list(map(int,loss[ids,t]))
                assert row['regrets']=='|'.join(map(str,vals))
                yield [a,b,k,t+1,len(ids),min(vals),max(vals),vals[0],vals[low],vals[high],
                       F(sum(vals),len(vals)),low,risk.count(min(risk)),'|'.join(map(str,risk))]
        assert next(rows,None) is None


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b eighths held count best worst canonical chosen reverse random index ties brier'.split())
        out.writerows(trial())
