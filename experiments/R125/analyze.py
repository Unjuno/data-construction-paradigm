from run import np,sys,choose
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
for n in (64,256):
    x = a[a['n']==n]
    r, = x[x['selected']==1]
    s, = x[x['source']==1]
    print(r,'gain',s['target']-r['target'],'half',x['target'][len(x)//2])
    for k in ('drift','law','target'):
        j = choose(x[k])
        print(k,x['partner'][j],x['target'][j])
