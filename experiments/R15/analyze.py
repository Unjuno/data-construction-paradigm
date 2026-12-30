import sys
import csv
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R09.analyze import analyze, np

m = analyze(sys.argv[1],range(1500,1516),'random_4','selected_4')
with open(sys.argv[1]) as f:
    rows = [r for r in csv.DictReader(f) if r['method']=='selected_4']
for r in rows:
    assert int(r['best'])==min(range(12),key=lambda j:float(r[f'loss_{j}']))
print(Counter(r['kind_'+r['best']] for r in rows))
print('total search seconds',sum(float(r['search_s']) for r in rows))
print('4x wins vs random',np.sum(m['selected_4']<m['random_4']))
print('4x wins vs bounded',np.sum(m['selected_4']<m['bounded_4']))
