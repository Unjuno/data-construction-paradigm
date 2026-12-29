## R07 independent replication

Same environment, split, checks and commands as R06 in this directory using confirmation.csv for archived analysis. R06 was reproduced byte-for-byte after adding an optional source hook. Each shuffle permutes whole training rows only, with identical indices for velocity and kinetic. No changes to training or probe budgets.

PASS. Across 32 draws kinetic to velocity 64-shot MSE .35655. Paired benefits .23210 [.20757,.25663] over random and .23776 [.21626,.25927] over shuffled kinetic. Raw ridge .00118 outperforms all three. At 16 shots .81420 vs raw .59866. Reverse at 64 improves from 1.81617 to 1.51075 but even a constant gets 1.24872. Different target scaling and readout error preclude a simple symmetry claim.

Self-audit. The learned encoder exposes more linear velocity signal to a new head in this protocol. This rejects a pure update-count explanation. It does not establish kinetic inversion, novel mechanism transfer or computational savings. For each initial x, −x gives the same kinetic labels and opposite velocities. Only access to the initial input breaks the ambiguity. The chosen target relation is designed, and the label distribution could still influence optimization. Next isolate axis overlap at matched population label distribution.
