from run import *
import csv
from scipy.stats import ttest_ind,spearmanr
from R133.run import np,reference,audit
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(13)).reshape(128,19)
assert (a['seed']==np.arange(14100,14228)[:,None]).all()
assert (a['arm']==['local','excluded','duplicate']+[f'random{i}' for i in range(16)]).all()
with open(sys.argv[1]) as f:
    bits = [np.array(list(r['T']),int).astype(bool)
            for r in csv.DictReader(f) if r['arm']=='local']
known = reference()[2]
bad = np.array([not (np.array_equal(m,known) or np.array_equal(~m,known)) for m in bits])
lost = np.array([1-audit(m)[0] for m in bits])
r = a['full']
gain = r[:,3:].mean(1)-r[:,0]
for g in (bad,~bad):
    if g.any():
        print(g.sum(),gain[g].mean(),r[g,:3].mean(0))
if min(bad.sum(),(~bad).sum())>=8:
    print(ttest_ind(gain[bad],gain[~bad],equal_var=False).confidence_interval())
print(spearmanr(lost,gain).statistic,gain.mean())
print(a['setup_s'][:,0].sum(),a['fit_s'][:,0].sum(),a['audit_s'].sum())
