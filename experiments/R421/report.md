## R421 — PASS known, UNCERTAIN unseen
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation including imports 2.22 s.

Random minus selected MAE .000428 [.000198,.000657] on source families and −.000082 [−.000299,.000136] on unseen periods (paired 97.5%). All selected masks had zero normalized overlap with both source patterns. Mean unseen overlaps .204 and .207 exceeded first random .195 and .190. Independent per-state random schedules achieved .004709 and .004526 on withheld patterns versus selected .005143 and .004944. This descriptive result suggests testing complementary schedules across states.

Search consumed 2048 extra binary readings and 128 mask scores in addition to R418 source costs. All arms use the same 64 query events and 64 transmitted bits except full destinations (128 bits). No held-out pattern, future label or test measurement selects schedules. The search learned to cancel sampled drift, with no established advantage on unseen periods. Repetition across states is a design restriction. Endpoints still supplied.
