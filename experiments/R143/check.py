from run import *
from R137.run import design as old
m = next(lock(143))[4]
b,f,h,y = bank(143,8,m)
x = sample(143,8)[0]
for j in range(4):
    u,v,w = f[:,0],f[:,j+1],h[:,j]
    np.testing.assert_array_equal(design(b,f,h,j,0)[:,:18],old(b,u,v))
    raw = 2*m[0,x]+m[j+1,x]
    for i,z in enumerate((1-u-v+w,v-w,u-w,w)):
        np.testing.assert_array_equal(z,(raw==i).mean(1))
