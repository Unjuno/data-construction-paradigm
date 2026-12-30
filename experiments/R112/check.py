from run import *
for rate in (0,.5,1):
    x,p,o,k,pairs,c = sample(np.random.default_rng(112),32,40000,rate)
    assert abs(c/(40000*64)-rate)<.002
    s = ((2*p-1)**2).mean()
    v = (1-s)/256
    for i,h in enumerate(partitions(pairs)):
        a,b,_ = moments(h)
        expected = s if i else s+2*rate*v
        assert abs(a-expected)<.00025
        assert abs(b-(s+(1+rate)*v-expected))<.00025
