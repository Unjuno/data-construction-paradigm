import csv
import sys
from pathlib import Path
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R446.run import np,AMPS,GRID,TARGET,data,ExtraTreesRegressor


def fit(prefix,amps):
    X,Y = [np.vstack(a) for a in zip(*data(prefix,amps,[3]))]
    model = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,random_state=445)
    return model.fit(X,Y-Y[:,:1])


def trial():
    for rep in range(16):
        prefix = 44801+2*rep
        models = [fit(prefix,amps) for amps in (AMPS,GRID)]
        for b,(X,Y) in enumerate(islice(data(prefix+1,TARGET,[32]),4)):
            choices = [m.predict(X).argmin(1) for m in models]
            for i,row in enumerate(Y):
                yield rep,b,i,choices[0][i],choices[1][i],*row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep batch path extreme graded'.split()+[f'y{i}' for i in range(9)])
        out.writerows(trial())
