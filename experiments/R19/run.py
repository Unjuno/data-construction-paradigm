import csv
import sys
from time import perf_counter_ns as clock
import numpy as np

HORIZONS = (4,8,12,16,20,64,256,1024)


def enumerate_paths(n,k):
    weights = [k**j*(8*n-k)**(n-j) for j in range(n+1)]
    total = 0
    for path in range(1 << n):
        flips = path.bit_count()
        if flips % 2:
            total += weights[flips]
    return total


def oracle(n,k):
    even,odd = 1,0
    stay = 8*n-k
    for _ in range(n):
        even,odd = even*stay+odd*k,odd*stay+even*k
    assert even+odd == (8*n)**n
    return odd,even+odd


def infer(n,prob):
    return (1-(1-2*prob)**n)/2


def trial(seed,cache):
    rng = np.random.default_rng(seed)
    for n in HORIZONS:
        k = int(rng.integers(1,9))
        start = clock()
        flips = rng.random(64*n)<k/(8*n)
        generation = clock()-start
        start = clock()
        short = int(flips[:64].sum())
        full = int(flips.sum())
        fitting = clock()-start
        start = clock()
        predictions = [infer(n,short/64),infer(n,full/(64*n)),infer(n,4.5/(8*n)),0.]
        inference = clock()-start
        start = clock()
        num,den = oracle(n,k)
        truth = num/den
        verification = clock()-start
        elapsed = ''
        if n<=20 and (n,k) not in cache:
            start = clock()
            cache[n,k] = enumerate_paths(n,k)
            elapsed = clock()-start
        if n<=20:
            assert cache[n,k]==num
        yield [seed,n,k,short,full,*predictions,truth,generation,fitting,inference,
               verification,elapsed]


if __name__=='__main__':
    cache = {}
    with open(sys.argv[1],'x') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed n k hits64 hits64n fixed scaled prior zero truth generation_ns fit_ns inference_ns oracle_ns enumeration_ns'.split())
        for seed in range(1900,1932):
            writer.writerows(trial(seed,cache))
