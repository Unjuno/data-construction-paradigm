## R436 — UNCERTAIN
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Shared simulation 7.13 s training and 2.27 s test excluding imports.

Breadth minus repetition .001833 [.000746,.002920]. The interval excludes zero but straddles the registered .001. MAEs for one, four and sixteen paths were .030351, .028659 and .028518. Pure change .030887. No equivalence conclusion for four versus sixteen.

Each arm consumed 97920 modeled events with shared prefixes. Actual vectorized implementation generated 1536 laws × (64+128) events per replicate including discarded observations. Candidate scores consume 31 per retained law. Different reset and computation costs remain. Target queries were independent and paired across arms. A small number of poor choices may dominate breadth risk. Next obtain a larger independent estimate including selection frequencies.
