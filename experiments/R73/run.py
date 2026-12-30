import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R72.run import reference,gates

RATIOS = (1,2,3,4,6,8)


def evaluate(L):
    start = perf_counter()
    data = reference(L)
    ref_time = perf_counter()-start
    for ratio in RATIOS:
        B = ratio*L*L
        start = perf_counter()
        mass,stop,more = gates(L,B,8,32,data)
        costs = [2*(B-32+24*mass[:,q:].sum()/mass.sum()) for q in range(10)]
        risks = [stop[:,q:].sum()+more[:,:q].sum() for q in range(10)]
        yield ratio,risks,costs,ref_time,perf_counter()-start


if __name__=='__main__':
    source = list(evaluate(8))
    lock = {r:min(range(10),key=v.__getitem__) for r,v,*_ in source}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L ratio reads threshold risk transitions fixed matched ref_s grid_s'.split())
        for L,grid in [(8,source),(20,evaluate(20))]:
            for r,v,c,ref,elapsed in grid:
                for q in range(10):
                    out.writerow([L,r,L*L*r,q,v[q],c[q],lock[8],lock[r],ref,elapsed])
