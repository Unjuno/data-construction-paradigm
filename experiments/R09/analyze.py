import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci, np


def analyze(path,seeds,first,second):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            g = d.setdefault(r['method'],{})
            s = int(r['seed'])
            assert s not in g
            g[s] = float(r['error'])
    assert all(set(g)==set(seeds) for g in d.values())
    m = {k:np.array([g[s] for s in seeds]) for k,g in d.items()}
    for k,v in m.items():
        print(k,ci(v))
    print('primary',ci(m[first]-m[second]))
    return m


if __name__ == '__main__':
    analyze(sys.argv[1],range(900,908),'heat','joint')
