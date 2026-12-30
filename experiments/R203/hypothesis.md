## R203 Replicate scaling
H. With 256 ordered triples and common gap pair, population Bayes accuracy exceeds .60 at each R202 strength.
T. Seeds 20300–20331, 1024 worlds per strength and seed. Sample uniform drift, law and one of six gap pairs, then nested 2,16,64,256 independent triple draws from the exact conditional law. Marginalize over drift, law and gaps with correct uniform prior using multinomial counts. Estimate accuracy by mean max posterior and realized classification. Compare local and global. Check two-view result vs R202 and derive limiting accuracy under persistent shared clock.
D. Seed paired 97.5% t intervals on posterior accuracy. PASS both lower bounds >.60, FAIL either upper below else UNCERTAIN.
C. Global flag per trajectory makes gap unobservable under global law. Weak local signal may require far more views.
U. Informed classifier with known strength, no timing leakage, simulation of sufficient observations rather than full paths. Count observation and likelihood costs separately.
