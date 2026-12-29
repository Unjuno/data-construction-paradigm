import sys
import csv
from functools import lru_cache


@lru_cache(None)
def survival(L,h,up_first):
    # Position before pair i equals 2*(j-i), with j ups so far.
    a = [1]
    for i in range(L*L//2):
        limit = i+(h-1)//2
        nxt = [0]*min(len(a)+2,limit+2)
        for j,v in enumerate(a):
            nxt[j] += v
            if not up_first or 2*(j-i)+1<h:
                nxt[j+1] += v<<1
            if j<limit:
                nxt[j+2] += v
        a = nxt
    return tuple(a)


def numerator(L,k,h,up_first):
    up,down = 4*L+k,4*L-k
    # Horner evaluation of homogeneous polynomial of surviving path weights.
    a = survival(L,h,up_first)
    alive = a[-1]
    power = 1
    for c in reversed(a[:-1]):
        power *= down
        alive = alive*up+c*power
    return (8*L)**(L*L)-alive*down**(L*L+1-len(a))


def trial(L):
    den = (8*L)**(L*L)
    assert survival(L,L,True)==survival(L,L,False)==survival(L,L-1,False)
    for k in range(-4,5):
        for h in (L-1,L):
            up = numerator(L,k,h,True)
            down = numerator(L,k,h,False)
            assert 0<=down<=up<=den
            if h==L:
                assert up==down
            gap = (up-down)/den
            yield L,k,h,up/den,down/den,gap,gap**2/4


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L k barrier up_first down_first gap floor'.split())
        for L in (4,8,16,32,64):
            out.writerows(trial(L))
