import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci,np


def analyze(path,seeds):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    a = {(r['target'],r['method'],int(r['seed'])):float(r['normalized']) for r in rows}
    assert len(a)==len(rows)
    for t in sorted({r['target'] for r in rows}):
        s,i = [np.array([a[t,m,k] for k in seeds]) for m in ('shared','independent')]
        print(t,round(s.mean(),6),round(i.mean(),6),ci(i-s),a.get((t,'full',0)))


if __name__=='__main__':
    analyze(sys.argv[1],range(3600,3632))
