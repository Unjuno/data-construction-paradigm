import sys
import csv
from pathlib import Path
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
with open(Path(__file__).resolve().parents[1]/'R369/codes.csv') as f:
    original = list(csv.DictReader(f))
loss = ['loss'+str(i) for i in range(1,5)]
valid = {}
for k in range(1,8):
    group = [r for r in rows if int(r['eighths'])==k]
    assert len(group)==4
    if k==4:
        for r,s in zip(group,original):
            assert r['cuts']==s['cuts'] and all(int(r[j])==4*int(s[j]) for j in loss)
    valid[k] = {r['cuts'] for r in group if not any(int(r[j]) for j in loss)}
    print(k,sorted(valid[k]),min(int(r['symbols']) for r in group if r['cuts'] in valid[k]))
print('shared',valid[2]&valid[6])
