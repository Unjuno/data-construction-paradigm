from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,2,2)
for i,(k,v) in enumerate(zip(('rho','seed','diverse','exact'),(TEST,range(21800,21832),[0,1],[0,1]))):
    assert (np.moveaxis(a[k],i,-1)==np.array(v)).all()
assert (a['code']==a['code'][0]).all()
assert (a['code_tv']<=a['tv']+1e-12).all()
for k in ('tv','error','code_tv','accuracy'):
    print(k,a[k].mean(1) if k=='accuracy' else a[k][0].mean(0))
z = a['accuracy'][::2].mean(0)
diff = z[:,1]-z[:,0]
for d in (diff[:,1]-diff[:,0],diff[:,0],diff[:,1]):
    if d.std(ddof=1)==0:
        print("constant contrast",d.mean())
        continue
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['candidates'][0].sum(0),a['setup_s'].max(),a['gen_s'][0,:,0,0].sum(),*[a[k][0].sum() for k in ('greedy_s','unused_s','fit_s')],a['test_s'][:,:,0,0].sum(),a['infer_s'].sum())
