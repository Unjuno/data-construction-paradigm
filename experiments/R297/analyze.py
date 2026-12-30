from run import mp,np,binom,sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,2)
obs = a['errors'].mean(0)/512
exact = np.array([binom.sf(15,64,3/32),binom.cdf(15,64,3/8)])
print(obs,exact,a['seconds'].sum())
assert np.max(abs(obs-exact))<.01 and exact.max()<.1
for L in (32,64,128,256):
    H = 2**L
    gap = mp.mpf('.75')*(mp.exp(H*mp.log1p(-mp.mpf('.5')/H))-mp.exp(H*mp.log1p(-mp.mpf(2)/H)))
    risks = []
    for c in (mp.mpf('.75'),mp.mpf(1)):
        # One or more changes favors the higher probability for all these sizes.
        p,q = 2*c/H,c/(2*H)
        assert mp.log(p/q)+63*(mp.log1p(-p)-mp.log1p(-q))>0
        error = (mp.exp(64*mp.log1p(-p))-mp.expm1(64*mp.log1p(-q)))/2
        risks.append(float(gap*error))
    print(L,*risks,float(gap)*exact.mean())
