import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R119.run import execute,np,likelihood,MASKS,equality


def population(L,rho=.6):
    conditional = []
    for k in range(-4,5):
        x,y = likelihood(.5+k/(8*L)).reshape(2,9)
        conditional.extend([x,x+(y-x)*rho/.6])
    v = np.array(conditional)
    means = v@MASKS.T
    cov = v.T@v/len(v)-np.outer(v.mean(0),v.mean(0))
    scores = ((MASKS@cov)*MASKS).sum(1)
    np.testing.assert_allclose(scores,means.var(0),atol=1e-14,rtol=0)
    return scores


if __name__=='__main__':
    execute(sys.argv[1],12000,8,256)
