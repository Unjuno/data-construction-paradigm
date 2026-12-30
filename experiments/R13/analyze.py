import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R09.analyze import analyze, np


def summarize(path,seeds,first,second):
    m = analyze(path,seeds,first,second)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for k in m:
        group = [r for r in rows if r['method']==k]
        print(k,'nonfinite scenes',sum(int(r['bad_scenes']) for r in group),
              'median of medians',np.median([float(r['median']) for r in group]))


if __name__=='__main__':
    summarize(sys.argv[1],range(1300,1324),'cubic_4','linear_4')
