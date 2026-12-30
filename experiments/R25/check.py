from run import world,channel,np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R19.run import oracle, enumerate_paths
from R22.run import counter

for n in range(2,17,2):
    _,t = world(n)
    for k in range(1,9):
        num,den = oracle(n,k)
        assert num==enumerate_paths(n,k)
        total = odd = 0
        for path in range(1<<(n//2)):
            flips = [(path>>j)&1 for j in range(n//2) for _ in range(2)]
            count = path.bit_count()
            w = k**count*(8*n-k)**(n//2-count)
            total += w
            odd += w*(sum(flips)%2)
        assert total==(8*n)**(n//2) and odd==0
        assert abs(t[k-1]-num/den)<1e-13 and t[k+7]==0
for n in (16,64,256,1024):
    p,t = world(n)
    np.testing.assert_allclose(channel(p,64*n,'four'),counter(n,.5,.05),atol=1e-11)
    for k in range(1,9):
        num,den = oracle(n,k)
        assert abs(t[k-1]-num/den)<1e-13
