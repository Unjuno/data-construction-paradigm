import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R69.run import gates


def trial():
    for L in (4,8,16,32):
        start = perf_counter()
        B = 8*L**2
        mass,stop,more = gates(L,B,8,32)
        losses = [stop[:,q:].sum()+more[:,:q].sum() for q in range(10)]
        if L==4:
            winner = min(range(10),key=losses.__getitem__)
        elapsed = perf_counter()-start
        for q,risk in enumerate(losses):
            prob = mass[:,q:].sum()/mass.sum()
            yield L,B,q,int(q==winner),risk,prob,2*(B-32+24*prob),elapsed


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L reads threshold selected risk stop transitions seconds'.split())
        out.writerows(trial())
