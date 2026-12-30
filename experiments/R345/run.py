import csv
from pathlib import Path
import sys

source = Path(__file__).resolve().parents[1]/'R344/risk.csv'
with open(source) as src, open(sys.argv[1],'x') as dst:
    out = csv.writer(dst,lineterminator='\n')
    out.writerow('seed gap shift rep sign balanced correct duplicate oracle outcome'.split())
    for r in csv.DictReader(src):
        key = [int(r[k]) for k in 'seed gap shift rep sign'.split()]
        risks = {-1:float(r['left']),1:float(r['right'])}
        diff = risks[-key[-1]]-risks[key[-1]]
        out.writerow([*key,sum(risks.values())/2,risks[key[-1]],risks[int(r['duplicate'])],
                      min(risks.values()),int(diff>1e-12)-int(diff< -1e-12)])
