from run import np,episodes,choose,past

h,k = episodes(np.random.default_rng(2),'persistent',(4,512))
for width in (128,512):
    before = choose(h,k,.36,width)
    assert np.all(before[:,:128]==2)
    for t in (128,200,511):
        r = k.copy()
        r[:,t:] = h[:,t:]
        np.testing.assert_array_equal(choose(h,r,.36,width)[:,:t+1],before[:,:t+1])
        x = slice(max(0,t-width),t)
        num,den = past(h,k,width)
        np.testing.assert_array_equal(num[:,t],((h[:,x]**2-k[:,x]**2)//4).sum(1))
        np.testing.assert_array_equal(den[:,t],(h[:,x]*(h[:,x]-1)//2).sum(1))
