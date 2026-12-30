import sys
import csv
from time import perf_counter
from pathlib import Path
from itertools import product
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R444.run import AMPS,np,worlds,ratio,factors,combine
from R443.run import matrix,evolve

WEIGHTS = list(product((0,.5,1),repeat=2))
TARGET = [(.03,.09),(.09,.03),(.06,.06),(.09,.09)]


def candidates(f,order):
    r,p = 1-f[:,:,0],ratio(f)
    x,z = factors(f,order)
    features = np.column_stack([abs(x-r),abs(z-p)])
    arms = [combine(r+w*(x-r),p+v*(z-p)) for w,v in WEIGHTS]
    assert np.allclose(f,arms[0])
    return features,arms


def dataset(prefix,amps,level):
    for b in range(16):
        _,_,truth,f,order = next(worlds(prefix,b,[amps[b%4]]))
        X,arms = candidates(f,order)
        y = evolve(matrix(np.stack([truth,*arms])),level)[:,:,0,0].T
        yield X,abs(y[:,1:]-y[:,:1])


def fit():
    X,Y = [np.vstack(a) for a in zip(*dataset(44501,AMPS,3))]
    fixed = Y.mean(0).argmin()
    model = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,random_state=445)
    model.fit(X,Y-Y[:,:1])
    return model,fixed,X,Y


def trial():
    start = perf_counter()
    model,fixed,X,Y = fit()
    print('fit',perf_counter()-start,'fixed',fixed)
    for i,(x,y) in enumerate(zip(X,Y)):
        yield 0,i//256,i%256,fixed,-1,*x,*y
    start = perf_counter()
    for b,(X,Y) in enumerate(dataset(44502,TARGET,32)):
        choices = model.predict(X).argmin(1)
        for i,(x,y) in enumerate(zip(X,Y)):
            yield 1,b,i,fixed,choices[i],*x,*y
    print('evaluation',perf_counter()-start)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('test batch path fixed choice'.split()+[f'x{i}' for i in range(8)]+[f'y{i}' for i in range(9)])
        out.writerows(trial())
