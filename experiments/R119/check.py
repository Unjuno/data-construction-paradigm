from run import *
assert len(np.unique(MASKS,axis=0))==255 and not MASKS[:,0].any()
assert (MASKS.sum(1)>0).all()
a,b,c = views(119,8,256)
np.testing.assert_allclose(score(a,b),[np.mean(m[a]*m[b])-m[a].mean()*m[b].mean() for m in MASKS],atol=1e-14)
rng = np.random.default_rng(119)
for rho in (0,.6):
    p = np.full(100000,.45)
    freq = np.bincount(draw(rng,p,rho),minlength=9)/len(p)
    assert abs(freq-likelihood(.45)[int(rho>0)].ravel()).max()<.006
