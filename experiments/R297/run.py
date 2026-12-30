import csv
import sys
from pathlib import Path
from itertools import product
from time import perf_counter
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R296.run import mp
from scipy.stats import binom


def verify():
    for L in (4,8,12,32,64,128,256):
        H = 2**L
        for width in ([2*H,8] if L<=12 else [8]):
            for threshold in (1,4):
                changes = sum(u<threshold and y!=0 for u,y in product(range(width),range(4)))
                assert F(changes,4*width)==F(3*threshold,4*width)


def trial():
    verify()
    for seed in range(29712,29840):
        rng = np.random.default_rng(seed)
        for threshold in (1,4):
            start = perf_counter()
            u = rng.integers(8,size=(512,64),dtype=np.uint64)
            y = rng.integers(4,size=u.shape,dtype=np.uint8)
            # Grid indices at L=32 represent inputs in units of 2^(-33).
            changes = ((u<threshold)&(y!=0)).sum(1)
            errors = ((changes>15)!=(threshold==4)).sum()
            yield [seed,threshold,errors,changes.mean(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed threshold errors mean_changes seconds'.split())
        out.writerows(trial())
