import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R446.run import np,fit,AMPS,GRID,TARGET,data,worlds,candidates,matrix,evolve


def frozen():
    models = [fit(amps)[0] for amps in (AMPS,GRID)]
    saved = np.loadtxt(Path(__file__).resolve().parents[1]/'R446/coverage.csv',
                       skiprows=1,delimiter=',').reshape(16,256,-1)
    for b,(X,) in enumerate(data(44602,TARGET,[])):
        for j,m in enumerate(models):
            assert np.array_equal(m.predict(X).argmin(1),saved[b,:,4+j])
    return models


def trial():
    models = frozen()
    for b in range(64):
        _,_,truth,f,order = next(worlds(447,b,[TARGET[b%4]]))
        X,arms = candidates(f,order)
        choices = [m.predict(X).argmin(1) for m in models]
        y = evolve(matrix(np.stack([truth,*arms])))[:,:,0,0].T
        for i,row in enumerate(abs(y[:,1:]-y[:,:1])):
            yield b,i,choices[0][i],choices[1][i],*row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path extreme graded'.split()+[f'y{i}' for i in range(9)])
        out.writerows(trial())
