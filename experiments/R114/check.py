from run import lock,np
from R113.run import learn
a = list(lock(114))
b = list(learn(114))
for i,j in [(0,1),(1,0)]:
    np.testing.assert_array_equal(a[i][3][1],b[j][2][1])
    np.testing.assert_array_equal(a[i][4][2],b[j][3][2])
