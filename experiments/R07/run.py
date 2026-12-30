import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R06.run import run, trial


def extra(inputs, rng):
    import copy
    inputs['permuted'] = copy.deepcopy(rng).permutation(inputs['kinetic'])


if __name__ == '__main__':
    run(sys.argv[1],range(700,732),lambda seed: trial(seed,extend=extra))
