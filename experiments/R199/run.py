import csv
import sys
from pathlib import Path
from time import perf_counter
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R195.run import np,train,states,risk


def trial():
    start = perf_counter()
    w = train()[:,:2]
    rows = {L:list(states(L,.6,4)) for L in (16,48)}
    setup = perf_counter()-start
    start = perf_counter()
    for o,m,h,t in product(rows,repeat=4):
        for j in range(36):
            b = np.array([1,1/m,rows[h][j][0][2]])
            B = np.kron(np.eye(2),np.kron(b[:,None],np.eye(10)))
            p = rows[o][j][2]
            y = rows[t][j][3]
            losses,flag = risk(w,b,B,p,y)
            yield [o,m,h,t,j,*losses,flag,setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('obs meta orientation target state original averaged enumerated setup_s elapsed_s'.split())
        out.writerows(trial())
