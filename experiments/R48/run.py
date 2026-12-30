import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R46.run import events,observe,metrics,targets
from R30.run import small,joint


def trial():
    x,y = events()
    t = targets()['terminal']
    for key,cost in [('endpoint',2),('joint',3)]:
        for budget in range(1025):
            m,l = budget//cost,(1024-budget)//(cost+1)
            start = perf_counter()
            if key=='endpoint':
                mass = joint(small(x[1],m,1),small(y[1],l,1))
            else:
                mass = observe('joint',m,l)
            stats = metrics(mass,t)
            yield key,budget,m,l,cost*m+(cost+1)*l,*stats,perf_counter()-start


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor budget m l cost mse law_bits zero residual seconds'.split())
        out.writerows(trial())
