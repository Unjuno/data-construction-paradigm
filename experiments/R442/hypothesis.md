## Different groupings for different mechanisms
H. When rate and jump partitions cross, separate unlabeled searches reduce long-time MAE by >.001 relative to rows and to one shared jump-based partition at 256 probes.
T. 4096 draws [442,batch,component], 16 batches. Independently uniform jump and rate patterns over all balanced two-high assignments with low/high .15/.85 for jump and .4/.8 for rate. Stratify same versus crossing partitions. Nested 16,64,256 probes per row. R441 jump selection, analogous rate selection on change fractions, group totals for conditional jump ratio. Compare rows, jump-based joint, rate-global factorization and two searches. Check count conservation and recovery. Report MAE by stratum.
D. Bonferroni 97.5% paired t intervals within crossing cases at 256 for rows minus separate and joint minus separate above .001 PASS, either upper below FAIL else UNCERTAIN.
C. Known strong separation helps selection. Shared factorization may fail under continuous or unbalanced patterns.
U. Known state count, candidate partitions and clock. No source labels. Same observations but two searches cost six scores.
