from run import np,choose,predict,joint
x = np.array([[1,1,1,1],[1,0,0,3],[2,1,0,0]])
np.testing.assert_array_equal(choose(x),[False,True,False])
np.testing.assert_allclose(predict(x),[.275,.3875,.2])
for h in range(4):
    np.testing.assert_allclose(joint(8)[h,:,:2],joint(8)[h,:,2:],atol=1e-12,rtol=0)
