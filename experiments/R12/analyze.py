import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R09.analyze import analyze

analyze(sys.argv[1],range(1200,1208),'passive_6','linear_6')
