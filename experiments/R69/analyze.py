import sys
import csv
from pathlib import Path
with open(Path(__file__).parents[1]/'R68/depth.csv') as f:
    a = {int(r['depth']):float(r['unknown']) for r in csv.DictReader(f)}
with open(sys.argv[1]) as f:
    b = {int(r['threshold']):float(r['risk']) for r in csv.DictReader(f)}
assert abs(b[0]-a[8])<1e-9 and abs(b[9]-a[32])<1e-9
print('gain',min(a[i] for i in (8,16,32))-b[3],'grid minimum',min(b,key=b.get))
