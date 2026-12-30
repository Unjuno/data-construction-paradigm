import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R13.run import run

if __name__ == '__main__':
    run(sys.argv[1], range(1400,1424), ['linear','cubic','bounded'])
