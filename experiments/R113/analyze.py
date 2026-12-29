import sys
import numpy as np
from scipy.stats import t


def analyze(path,first):
    a = np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,5)
    assert (a['seed']==np.arange(first,first+32)[:,None]).all()
    assert (a['name']==['learn','parity','contiguous','shuffled','known']).all()
    for k in ('cut','slope','mse','mae'):
        print(k,a[k].mean(0))
    print('recovery',a['recovery'][:,[0,3]].astype(float).mean(0))
    for i in range(1,5):
        d = a['mse'][:,i]-a['mse'][:,0]
        print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
    print(a['search_s'][:,0].sum(),a['shared_s'][:,0].sum(),a['fit_s'].sum(),
          a['test_s'][:,0].sum(),a['pred_s'].sum(),a['audit_s'].max())


if __name__=='__main__':
    analyze(sys.argv[1],11300)
