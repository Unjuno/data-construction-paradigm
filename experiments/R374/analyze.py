import csv
import sys
from collections import Counter
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==588
for r in rows:
    vals = list(map(int,r['regrets'].split('|')))
    assert len(vals)==int(r['count']) and vals[0]==int(r['canonical'])
for subset in [rows]+[[r for r in rows if int(r['held'])==j] for j in range(1,5)]:
    print(len(subset),Counter((int(r['best'])>0,int(r['worst'])>int(r['best'])) for r in subset),
          sum(int(r['count'])>1 for r in subset),sum(int(r['canonical'])>0 for r in subset))
print(max(rows,key=lambda r:int(r['worst'])-int(r['best'])))
