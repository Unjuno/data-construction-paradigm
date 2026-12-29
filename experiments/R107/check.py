from run import np,train,features,fit,predict
from R106.run import features as previous
x,y = train(107)
u,v = features(x,1,1),previous(x,'decay')
np.testing.assert_allclose(u,v[:,np.arange(16)%4!=2],atol=1e-12)
np.testing.assert_allclose(predict(fit(u,y),u),predict(fit(v,y),v),atol=1e-12)
