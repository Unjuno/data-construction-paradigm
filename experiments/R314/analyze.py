from run import csv,np,sys
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
def col(k):
    return np.array([float(r[k]) for r in rows]).reshape(64,28)
x = col('mae')
idx = col('selected').argmax(1)
assert np.array_equal(idx,col('score').argmax(1))
chosen = x[np.arange(64),idx]
print(x.mean(),chosen.mean(),x[:,0].mean(),x.min(1).mean(),np.unique(idx,return_counts=True))
d = x.mean(1)-chosen
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(col('setup_s')[:,0].sum(),col('search_s')[:,0].sum())
