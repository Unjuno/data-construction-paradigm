from run import *
rng = np.random.default_rng(151)
grid = np.array(np.meshgrid(*([np.linspace(0,1,101)]*2))).reshape(2,-1)
for coef in ([.4,.7],[1.2,-.2],[-1.,1.5],[0,0]):
    x = rng.normal(size=(100,2))
    y = x@coef+rng.normal(size=100)*.05
    u,v,c = solve(x,y)
    best = ((x@[u,v]-y)**2).sum()
    assert best<=((x@grid-y[:,None])**2).sum(0).min()+1e-10
    assert best<=((x@[c,c]-y)**2).sum()+1e-10
