## Side information and controlled observation
H. For R298, b bits giving the containing equal-width bin of the interval start change the optimal target-clock observation order to Theta(2^(L+1−b)) at fixed .1 worst-case endpoint error.
T. Generalize the transcript argument and upper bound for 0<=b<=L+1. Enumerate all starts for L=4,8,12 at every b. Probe eight positions from the bin boundary, compare flags and state changes using exact distribution of observed patterns. Record metadata bits separately. Check b=0 against R298 and b=L+1 against the known offset. Include irrelevant metadata control.
D. PASS if uniform lower and upper orders and endpoint checks hold, FAIL if contradicted else UNCERTAIN.
C. The metadata is independent of width yet may enable informative queries. Generating the bin is extra simulator access.
U. Target-clock only, known uniform start, no cost assumption for obtaining metadata.
