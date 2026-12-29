import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R13.analyze import summarize

summarize(sys.argv[1], range(1400,1424), 'spring_4', 'bounded_4')
