import csv
import sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
changes = [(rows[i-1],r) for i,r in enumerate(rows) if r['budget']!=r['m']]
bad = [(s,r) for s,r in changes if int(r['increase'])>0]
print(len(changes),sum(r['refines']=='0' for s,r in changes),len(bad),sum(s['ties']==r['ties']=='1' for s,r in bad))
print(bad[:1])
