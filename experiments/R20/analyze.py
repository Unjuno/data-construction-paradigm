import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci, np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
data = {(int(r['n']),int(r['block']),int(r['seed'])):float(r['mse']) for r in rows}
assert len(data)==len(rows)==108
residual = max(float(r['residual']) for r in rows if r['seed']=='0')
print('normalization residual',residual)
for n in (16,64,256,1024):
    print(n,[data[n,b,0] for b in (1,n//4,n//2)])
print('primary',data[1024,512,0]-data[1024,1,0])
print('MC',ci(np.array([data[1024,512,s]-data[1024,1,s] for s in range(2000,2032)])))
