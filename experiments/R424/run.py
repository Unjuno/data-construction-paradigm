import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R423.run import np,MODES,target


def panel(rng):
    drift = 2*(rng.permutation(16)<8)-1
    rates = .70+.25*MODES[:,:,None]*drift
    change = rng.random((4,16))<rates
    jump = rng.random((4,16))
    order = rng.permutation(4)
    temporal = 2*(rng.permutation(16)<8)-1
    return change,jump,order,temporal


def margin(data,p,choice):
    change,jump,_,temporal = data
    schedule = MODES[choice,:,None]*temporal
    return np.where(schedule>0,change&(jump<p),-(change&(jump>=p)).astype(int)).sum((1,2))


def trial():
    ys = [target(.70,p) for p in (.45,.55)]
    mid = np.mean(ys)
    for seed in range(424000,426048):
        rng = np.random.default_rng(seed)
        calibration,query = panel(rng),panel(rng)
        scores = ((MODES@(2*calibration[0]-1))**2).sum(2)
        order = query[2]
        choice = order[scores[:,order].argmin(1)]
        assert (scores[np.arange(4),choice]==scores.min(1)).all()
        for p,y in zip((.45,.55),ys):
            single = margin(query,p,order[0])
            adaptive = margin(query,p,choice)
            double = single+margin(calibration,p,calibration[2][0])
            preds = np.choose(1+np.sign([single,adaptive,double]),[ys[0],mid,ys[1]])
            for i in range(4):
                yield seed,p,i,choice[i],order[0],y,*preds[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed p mode choice random truth single adaptive double'.split())
        out.writerows(trial())
