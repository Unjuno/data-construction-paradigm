import sys
import csv
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {r['retention']:float(r['risk']) for r in rows}
assert len(a)==len(rows)==6
with open(Path(__file__).parents[1]/'R44/frontier.csv') as f:
    ref = {r['d']:float(r['intrinsic']) for r in csv.DictReader(f)}
assert abs(a['0.125']-ref['64'])<1e-9
print('fraction',(a['0.125']-a['1'])/(a['0.125']-a['raw']))
print('raw minus long counter',a['raw']-ref['1'])
print('max residual',max(float(r['residual']) for r in rows))
