from run import sys,csv,np
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
x = np.array([float(r['target']) for r in rows])
print(rows[0],len(rows),x.min(),x.mean(),x.max(),np.ptp(x))
