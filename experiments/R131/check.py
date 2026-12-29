from run import *
for rho in (.3,.6):
    p = np.array([.375,.5,.625])
    for j,u in enumerate(p):
        seq,v,_ = path_laws(u,rho,8)
        for i in (0,1):
            up = (seq==2)|((seq==1)&(i==0))
            steps = np.stack([up,seq-up],axis=2).reshape(len(seq),16)
            hit = (np.cumsum(2*steps-1,axis=1)>=3).any(1)
            ref = [passage(4,p,rho)[i,j],(1-rho)*passage(4,p,0.)[i,j]+rho*u*u]
            np.testing.assert_allclose(v@hit,ref,atol=1e-12,rtol=0)
