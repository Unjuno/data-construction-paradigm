import csv
import sys
from pathlib import Path
from collections import Counter
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
with open(Path(__file__).resolve().parents[1]/'R372/sweep.csv') as f:
    for r,s in zip(rows,csv.DictReader(f),strict=True):
        assert all(r[k]==s[k] for k in ('a','b','eighths','groups','binary'))
        assert r['joint']==s['minimum']
print(Counter(r['extra'] for r in rows),max(rows,key=lambda r:int(r['extra'])))
print('above two',sum(int(r['joint'])>2 for r in rows))
