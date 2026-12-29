import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R10.run import compare, np, simulate, run


def rotated(rng,x,v):
    q0,v0,h0 = np.split(x,3,1)
    z = np.c_[v0,-q0,h0]
    np.testing.assert_allclose((x*x).sum(1),(z*z).sum(1))
    return dict(rotated=simulate(z)[1])


if __name__ == '__main__':
    run(sys.argv[1],range(1100,1124),lambda seed:compare(seed,rotated))
