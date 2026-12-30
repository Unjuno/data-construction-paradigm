from run import np,views,select,partitions
from R23.run import mi

masks = partitions()[::193].astype(int)
for n in (256,4096):
    x,y,z = views(77,.1)
    for v in (y,z):
        scores = [mi(m[x[:n]],m[v[:n]]) for m in masks]
        i,s,_ = select(x[:n],v[:n],masks)
        np.testing.assert_allclose(s,max(scores),atol=1e-12)
        np.testing.assert_allclose(s,scores[i],atol=1e-12)
