from run import np,episodes,LAWS,ERRORS,disagreement

for j,law in enumerate(LAWS):
    h,k = episodes(np.random.default_rng(100+j),law,(100000,))
    e = ERRORS if j==0 else ERRORS.mean()
    assert abs(disagreement(h,k)-np.mean(2*e*(1-e)))<.003
for h in range(2,9):
    for up in range(h+1):
        x = np.arange(h)<up
        assert abs(disagreement(np.array([h]),np.array([2*up-h]))-
                   (x[:,None]!=x).sum()/(h*(h-1)))<1e-12
