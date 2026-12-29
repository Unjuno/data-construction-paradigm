from pathlib import Path
from time import perf_counter
import sys
import csv
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R105.run import np,train,fit,predict,test,reference

GRID = list(product((0,.5,1,1.5),(0,.5,1,1.5,2)))


def features(x,a,b):
    z,o,r = x.T
    u = z*r**(-float(a))
    return np.column_stack([u**i*t for i in range(4) for t in (np.ones_like(r),r,o*r**b)])


def select(seed):
    start = perf_counter()
    x,y = train(seed)
    shared = perf_counter()-start
    split = 3*2048
    scores = []
    clock = perf_counter()
    for a,b in GRID:
        u = features(x,a,b)
        model = fit(u[:split],y[:split])
        scores.append(np.mean((predict(model,u[split:])-y[split:])**2))
    winner = int(np.argmin(scores))
    search = perf_counter()-clock
    for i,(a,b) in enumerate(GRID):
        clock = perf_counter()
        model = fit(features(x,a,b),y)
        yield seed,a,b,scores[i],int(i==winner),shared,search,perf_counter()-clock,model


if __name__=='__main__':
    rows = [row for s in range(10700,10732) for row in select(s)]
    start = perf_counter()
    _,t = reference(28)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed a b validation chosen train_s search_s refit_s mse mae test_s predict_s reference_s'.split())
        for *stats,model in rows:
            seed,a,b = stats[:3]
            if (a,b)==GRID[0]:
                clock = perf_counter()
                x,y = test(seed,28,t)
                test_s = perf_counter()-clock
            clock = perf_counter()
            err = predict(model,features(x,a,b))-y
            out.writerow([*stats,np.mean(err**2),np.abs(err).mean(),test_s,perf_counter()-clock,audit])
