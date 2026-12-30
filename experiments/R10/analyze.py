import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R09.analyze import analyze, ci

m = analyze(sys.argv[1],range(1000,1024),'shuffled','joint')
print('heat minus joint',ci(m['heat']-m['joint']))
