import sys
import csv
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
def exact(r):
    return all(int(r['loss'+str(i)])==0 for i in range(1,5))
print('partitions',len(rows),'minimum',next(r for r in rows if exact(r)))
print('MAP',next(r for r in rows if int(r['map'])))
