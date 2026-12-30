import csv
import sys
from pathlib import Path
from fractions import Fraction as F
root = Path(__file__).resolve().parents[1]


def trial():
    for distance,path in [(7,'R404/complete.csv'),(8,'R403/prevalence.csv')]:
        with open(root/path) as f:
            for row in csv.DictReader(f):
                score = F(row['advantage'])
                raw,half = F(row['raw']),F(row['half'])
                assert F(row['chosen'])==(half if score>0 else raw)
                for cutoff in (0,4,8,16,32):
                    use = score>cutoff
                    yield [distance,row['seed'],row['j'],cutoff,int(use),score,raw,half,raw-half if use else 0]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('distance seed j cutoff use score raw half gain'.split())
        out.writerows(trial())
