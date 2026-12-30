## Transfer from scattered sensing to contiguous windows
H. Varying weighted sparse training beats fine training by >.003 and fixed weighted training by >.001 under unseen contiguous sensing.
T. Eight independent R364 fits seeds 365000–365007. Draw fixed and varying weighted training schedules with streams [365,seed,0/1] as in R364. Use [365,seed,2] to sample one ten-site contiguous interval per panel uniformly among 51 starts, same 16 windows per fit across all target cells [365,seed,3]. No wrap. Same 160 bits, 320 readings and zero fill. Report unique sites and positives. Evaluate all three forests on matched windows.
D. Bonferroni 97.5% paired fit t intervals on fine minus varying and fixed minus varying above .003 and .001 PASS, either upper below threshold FAIL otherwise UNCERTAIN.
C. Windows bias coverage toward central locations and concentrate within-row hits. No exact window-trained model. Separate marginal coverage from locality next.
U. New mask family, same physics and known window schedule. No adaptation. One window schedule per fit.
