## Underidentified transfer to a withheld decision
H. For some world and held-out threshold, two minimum-symbol codes that are both optimal for the other three tasks have different held-out values.
T. Repeat R373 exact partitions for all 147 world/prior cells and four leave-one-out folds. Retain every smallest code preserving all three source optima. Record count, best and worst integer held-out regret with prior-aware optimal readout, plus a canonical choice by lexicographic order of sorted block bitmasks independent of held-out score. Verify R373 joint minima. No selecting by withheld task.
D. At least one positive within-fold range PASS, all ranges zero FAIL. Report unavoidable loss versus ambiguous loss separately and distinguish ambiguity that includes a lossless solution.
C. Distinct source codes may coincide on all decisions if likelihood classes force a unique partition. A decoder trained on the withheld task is not zero-shot prediction.
U. Exact frozen-code readout potential only. Known law and task family, no data-driven learning. Folds are dependent.
