## R232 Derived reversal identifiability
H. None of the R225 staged four-symbol maps admit an exact deterministic reversal on a single compressed symbol. The equality control does.
T. Enumerate all 27 raw inputs per map. Check constant reversed symbol on each preimage. For R231 mixture compute joint distribution of symbol and reversed symbol, minimum deterministic error and conditional entropy in bits. Compare equality and raw controls, and record explicit counterexample inputs. Validate probability normalization, full support and reversal symmetry.
D. PASS zero of 64 staged maps exactly reversible, both controls reversible, positive minimal error for each failed map. FAIL any reversible staged map. UNCERTAIN on failed validation.
C. Invertibility of the complete raw representation is unnecessary. Extra side information or cross-view context could reduce error.
U. Single symbol exact reconstruction only. Distributional augmentation and downstream performance are separate questions.
