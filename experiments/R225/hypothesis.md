## R225 Two-stage search
H. At 5280 count states per menu, screening 132 candidates with 3 views and rescoring the top 16 at 8 views beats direct 8-view scoring of 32.
T. 64 seeds 22500–22563, R223 targets. Compare two-stage (132×20+16×165), direct 8 (32×165), direct 3 (264×20), random shortlist first 16 at 8. Shared prefixes and stable index ties. Time each strategy excluding common raw menu draws and laws. Audit target only after locking. Log rescore winner changes.
D. Paired seed 95% t lower two-stage minus direct 8 above 0 PASS, upper below FAIL else UNCERTAIN. Direct 3 exploratory. 
C. Screening overhead, excluded maps, and cheap short objectives with larger candidate menus may dominate. State counts are not identical FLOPs or wall time.
U. Known source law, finite synthetic search. No practical efficiency claim without timing.
