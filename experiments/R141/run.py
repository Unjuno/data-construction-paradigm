import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R140.run import execute

if __name__=='__main__':
    execute(sys.argv[1],14100,128,128)
