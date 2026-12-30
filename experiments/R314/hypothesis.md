## Automatic source selection
H. Choosing two training layouts by validation on other development layouts improves mean held-out risk by >.002 vs uniform random pair.
T. Seeds 314000–314063. Development bank of eight shapes: R312 shapes plus (0,1,2,6),(0,2,3,5),(0,2,4,6),(0,3,5,7),(0,1,4,5),(0,2,6,7). Hold out remaining 27 R313 universe shapes. Fit R313 mixed greedy for all 28 unordered development pairs at L8. Rank by mean empirical two-hit rate on fresh validation panels of the other six development shapes (512 wide each, conventions 0 and 8 balanced), ties by index. Compare uniform candidate average and fixed R312 pair at equal common-bank evaluation cost. Lock before L12 shifts 2/4/6. Record search time, amortized panel cost and target oracle diagnostic.
D. Paired seed t 95% interval mean candidate minus selected risk entirely above .002 PASS, below FAIL else UNCERTAIN.
C. Validation shapes vary with pair, and training-shift selection can favor poor interpolation. The fixed pair may already be strong.
U. Supplied development bank and simulator, full panels, same known metadata reliability. No target tuning.
