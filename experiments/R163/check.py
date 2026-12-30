from run import np,hit
from R131.run import passage
rng = np.random.default_rng(16399)
for rho in (.3,.6,.9):
    p = np.full(50000,.5)
    o = rng.choice([-1,1],len(p))
    for m in (0,1):
        y = hit(rng,12,p,o,m,rho)
        ref = passage(12,p[:1],rho) if not m else (1-rho)*passage(12,p[:1],0)+rho*.25
        err = y.mean()-ref.mean()
        print(rho,m,err)
        assert abs(err)<.012
