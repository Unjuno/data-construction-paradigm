from run import np,crossfit

rng = np.random.default_rng(79)
keys = rng.integers(195,size=512)
y = rng.integers(2,size=512)
pred,rate = crossfit(keys,y)
empty = 0
for i,k in enumerate(keys):
    other = (np.arange(len(y))-i)%2==1
    train = other & (keys==k)
    empty += int(not train.any())
    assert pred[i]==y[train if train.any() else other].mean()
assert rate==empty/len(y)
