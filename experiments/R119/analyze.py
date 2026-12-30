import sys
import numpy as np
from scipy.stats import t


def analyze(path,first):
    a = np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,255)
    assert (a['seed']==np.arange(first,first+32)[:,None,None]).all()
    assert (a['arm']==np.array(['paired','shuffle'])[None,:,None]).all()
    assert (a['chosen'].sum(2)==1).all()
    assert (a['chosen'].argmax(2)==a['score'].argmax(2)).all()
    selected = a[a['chosen']==1].reshape(32,2)
    uniform = a['risk'][0,0].mean()
    v = selected['risk']
    print('uniform',uniform,'selected',v.mean(0),'equality counts',selected['equality'].sum(0))
    for d in (uniform-v[:,0],v[:,1]-v[:,0]):
        print(d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if np.ptp(d)>0 else 'constant')
    print(selected['setup_s'][:,0].sum(),selected['search_s'].sum(0),selected['audit_s'].max())


if __name__=='__main__':
    analyze(sys.argv[1],11900)
