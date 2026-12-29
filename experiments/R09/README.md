## Shared R09–11 protocol
Cloud CPU Xeon Platinum 8573C, 4 CPU quota, 16 GiB, Python 3.12.14, numpy 2.3.5 and scipy 1.17.0. In each experiment folder run
```
export OPENBLAS_NUM_THREADS=1
python ../R09/check.py
python run.py fresh.csv
python analyze.py fresh.csv
```
For archived analysis use the tracked CSV instead. Timing includes all methods together, no search. Columns printed are mean and two-sided 95% Student interval across paired joint model and data seeds. Only preregistered primary contrasts drive decisions. MSE uses currents divided by fixed .1 conductivity. No fitted statistics.

Each initial row contains independent standard normal displacements, velocities and temperature anomalies on eight sites. Periodic nonlinear springs test transfer beyond linear waves. Heat diffuses and receives drag losses. Each trajectory contributes once, unique initial rows checked. Source labels only on first 1024, adaptation on next 32, last 512 evaluation only. No IDs or future inputs. Model has no biases. Shared draws and minibatches within seed. Source SGD step .025 on half summed squared error averaged over batch. Wave denotes future signed velocity. No flux head in source learning. Known sensor takes temperature difference across oriented edges. Reversing orientation would require different outputs on identical source data. Thus unspecified zero-shot orientation is unidentifiable. Simulation checks cover linear limit, thermal balance, periodic closure and symmetry.
