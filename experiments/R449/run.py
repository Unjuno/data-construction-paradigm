import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R446.run import np,GRID,TARGET,ExtraTreesRegressor,worlds,candidates,matrix,evolve
from R443.run import ratio,factors


def features(f,order):
    original,arms = candidates(f,order)
    r,p = 1-f[:,:,0],ratio(f)
    x,z = factors(f,order)
    signed = np.column_stack([x-r,z-p])
    assert np.array_equal(abs(signed),original)
    return np.column_stack([original,signed,r,p]),arms


def data(prefix,amps,level):
    for b,amp in enumerate(amps):
        _,_,truth,f,order = next(worlds(prefix,b,[amp]))
        X,arms = features(f,order)
        y = evolve(matrix(np.stack([truth,*arms])),level)[:,:,0,0].T
        yield X,abs(y[:,1:]-y[:,:1])


def fit(X,Y):
    model = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,random_state=445)
    return model.fit(X,Y-Y[:,:1])


def trial():
    times = np.zeros(2)
    for rep in range(16):
        prefix = 44901+2*rep
        X,Y = [np.vstack(a) for a in zip(*data(prefix,GRID,3))]
        models = []
        for j,n in enumerate((8,24)):
            start = perf_counter()
            models.append(fit(X[:,:n],Y))
            times[j] += perf_counter()-start
        for b,(X,Y) in enumerate(data(prefix+1,TARGET,32)):
            choices = [m.predict(X[:,:m.n_features_in_]).argmin(1) for m in models]
            for i,row in enumerate(Y):
                yield rep,b,i,choices[0][i],choices[1][i],*row
    print(times)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep batch path original augmented'.split()+[f'y{i}' for i in range(9)])
        out.writerows(trial())
