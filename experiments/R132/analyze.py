from run import np,sys
x = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(72,7)
assert (x['mask']==np.arange(1,8)).all()
assert (x['chosen'].sum(1)==1).all()
print('gaps',abs(x['full_tv'][:,5]-x['tv'][:,5]).max(),abs(x['tv'].max(1)-x['tv'][:,5]).max())
r = x[(x['L'][:,0]==32)&(x['rho'][:,0]==.6)]
print(r['covariance'][0],r['chosen'][0],r['mse'].mean(0),r['mse'].mean())
print((r['ambiguity']-r['mse']).mean(0))
print(x['search_s'].max(),x['audit_s'].max())
