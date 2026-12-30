from run import enumerate_paths,oracle,infer

for n in range(1,13):
    for k in range(9):
        num,den = oracle(n,k)
        assert num == enumerate_paths(n,k)
        assert abs(num/den-infer(n,k/(8*n)))<1e-13
