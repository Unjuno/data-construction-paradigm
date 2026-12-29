from run import oracle,predict,enumerate_paths,binom,betaincinv
from time import perf_counter

for L in (4,8,16,32):
    for k in range(-4,5):
        p = .5+k/(8*L)
        a,b = oracle(L,k)
        assert abs(predict(L,p)-a/b)<1e-11
        assert abs(betaincinv(L//2+1,L//2,binom.sf(L//2,L,p))-p)<1e-12
        if L==4:
            start = perf_counter()
            assert enumerate_paths(L,k)==a
            print(k,perf_counter()-start)
