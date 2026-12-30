import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R445.run import np,worlds,candidates,matrix,evolve,AMPS,TARGET,product,ExtraTreesRegressor

GRID = list(product((0,.04,.08,.12),repeat=2))


def data(prefix,amps,levels):
    for b in range(16):
        _,_,truth,f,order = next(worlds(prefix,b,[amps[b%len(amps)]]))
        X,arms = candidates(f,order)
        matrices = matrix(np.stack([truth,*arms]))
        losses = []
        for level in levels:
            y = evolve(matrices,level)[:,:,0,0].T
            losses.append(abs(y[:,1:]-y[:,:1]))
        yield X,*losses


def fit(amps):
    X,Y = [np.vstack(a) for a in zip(*data(44601,amps,[3]))]
    model = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,random_state=445)
    model.fit(X,Y-Y[:,:1])
    return model,Y.mean(0).argmin()


def trial():
    start = perf_counter()
    models = [fit(amps) for amps in (AMPS,GRID)]
    print('fit',perf_counter()-start)
    for b,(X,short,long) in enumerate(data(44602,TARGET,[3,32])):
        choices = [m.predict(X).argmin(1) for m,_ in models]
        for i in range(256):
            yield b,i,*[k for _,k in models],*[c[i] for c in choices],*short[i],*long[i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path fixedE fixedG extreme graded'.split()+[f'{k}{i}' for k in 'sy' for i in range(9)])
        out.writerows(trial())
