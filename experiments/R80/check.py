from run import np,partitions

ids = np.arange(195)
parts = list(partitions(ids))
np.testing.assert_array_equal(parts[1][2],ids)
for w,o,key in parts:
    assert key.min()>=0 and key.max()<195
    for i in ids:
        same = ids//3//w==i//3//w
        if o:
            same &= ids%3==i%3
        np.testing.assert_array_equal(key==key[i],same)
