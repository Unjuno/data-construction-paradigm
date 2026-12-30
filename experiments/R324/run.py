import sys
import csv
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R323.run import plan,observe,score,GAPS,SHIFTS,np


def select(z,gap,start,radius=0):
    starts = start+np.arange(8)+np.arange(-radius,radius+1)[:,None]
    k = np.isin(z[:,None,:]-starts.reshape(-1,1),(0,1,gap,gap+1)).sum(2)
    return ((1+15*k)/16.**k).mean(1).argmin()


def trial():
    for seed in range(324000,324064):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                obs,_ = observe(seed,g,d)
                start = perf_counter()
                z,base,_,full,h,c = plan(obs[:16])
                if h<0:
                    ids = [base]*5
                else:
                    a = round(c-3.5)
                    ids = [select(z,h,a),select(z,g,a),select(z,h,-d),
                           select(z,g,-d),select(z,h,a,2)]
                    assert ids[0]==full
                regenerated = np.vstack((z[:5],np.arange(8)-d))
                j = select(regenerated,g,-d)
                cost = perf_counter()-start
                values = np.array([score(row,sites,d) for row in z])
                yield [seed,g,d,h,c,*values[ids],score(regenerated[j],sites,d),
                       values.min(),values[base],cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift estimate center original true_gap true_anchor both smooth rebuilt oracle span seconds'.split())
        out.writerows(trial())
