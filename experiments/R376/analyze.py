import csv
import sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for k in ('base','free','nested','oracle'):
    v = [int(r[k]) for r in rows]
    print(k,sum(x>0 for x in v),sum(v),sum(x>int(r['base']) for x,r in zip(v,rows)))
bad = [r for r in rows if int(r['free'])>int(r['base'])]
print('strict',sum(r['ties']=='1' for r in bad),bad[:1])
for k in ('free_size','nested_size'):
    print(k,sum((int(r[k])-1).bit_length()>(int(r['m'])-1).bit_length() for r in rows))
