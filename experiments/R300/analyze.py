from run import csv,sys,np
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for row in rows[:6]:
    print(row['reliability'],row['risk'],row['oracle'])
x = np.array([float(r['risk']) for r in rows[6:]])
assert len(x)==128
print(x.mean(),x.std(ddof=1)/np.sqrt(len(x)),x.mean()-float(rows[3]['risk']))
