## R46 intermediate access
PASS. Joint four-bit normalized MSE .885898 vs uncompressed endpoint .912464, gain .026566. Mutual information with law .07046 vs .02507 bits. Pooled odd .917762 and total flips .955747. Joint and total have identical probability .67595 of zero, so avoiding silent observations alone cannot account for the gain.

The shifted phase touches independent pairs when the original phase is aligned and vice versa. For an aligned dependent window, two flips occur with probability .9p+.1p², compared with p² for independent flips. Two saturating counters separate this rare signature from isolated flips. This is a designed sensor with known-law decoding. It adds 426 midpoint readings to 1022 transitions. The result does not show superiority at matched read cost. The R45 endpoint benchmark cannot recover these distinctions by postprocessing.

R25 CPU environment, no seeds. Run python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. windows.csv includes R45 raw and 1 (clipped, full retention). Direct enumeration of five windows including saturation agreed within 1e-12; R45 replay passed. Max residual 2.23e-14.
