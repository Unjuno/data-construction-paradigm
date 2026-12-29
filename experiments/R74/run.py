import csv
import sys
from pathlib import Path
from time import perf_counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R73.run import RATIOS,reference
from R53.run import components
from R68.run import uncertainty,GRIDS


@lru_cache(None)
def order_variance(h):
    return uncertainty(h,GRIDS[-1])


def evaluate(L,lock=None):
    start = perf_counter()
    data = reference(L)
    ref = perf_counter()-start
    for r in RATIOS:
        B = r*L*L
        depths = range(33) if lock is None else sorted({0,8,32,lock[r]})
        for d in depths:
            start = perf_counter()
            parts = components(L,B,d,False,data)
            risk = sum(base+scale*order_variance(h) for h,base,scale in parts)
            yield L,r,B,d,2*(B-d),risk,perf_counter()-start,ref


if __name__=='__main__':
    source = list(evaluate(8))
    lock = {r:min((x for x in source if x[1]==r),key=lambda x:x[5])[3] for r in RATIOS}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L ratio reads depth transitions risk seconds reference_s selected'.split())
        for row in source+list(evaluate(20,lock)):
            out.writerow([*row,lock[row[1]]])
