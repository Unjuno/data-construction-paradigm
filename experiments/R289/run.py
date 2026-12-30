import csv
import sys
from fractions import Fraction as F

UNIT = 1<<192


def refresh(k,sign):
    # Bound the sixteenth root on a common fixed-point grid.
    power = 16*k+sign*(k-4)
    target = UNIT**16
    lo,hi = 0,UNIT
    while lo+1<hi:
        mid = (lo+hi)//2
        if mid**16<<power <= target:
            lo = mid
        else:
            hi = mid
    return lo,lo if lo**16<<power==target else hi


def endpoint(k,sign):
    a,b = refresh(k,sign)
    lo,hi = UNIT-b,UNIT-a
    for _ in range(k):
        lo,hi = lo*lo//UNIT,(hi*hi+UNIT-1)//UNIT
    return F(UNIT+3*lo,4*UNIT),F(UNIT+3*hi,4*UNIT)


def trial():
    assert refresh(4,-1)==refresh(4,1)==(UNIT//16,UNIT//16)
    for k in (4,8,16,32,64):
        for sign in (-1,0,1):
            a,b = refresh(k,sign)
            lo,hi = endpoint(k,sign)
            assert 0<=hi-lo<F(1,10**30)
            yield [k,sign,F(a,UNIT),F(b,UNIT),lo,hi]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L sign rate_lo rate_hi lo hi'.split())
        out.writerows(trial())
