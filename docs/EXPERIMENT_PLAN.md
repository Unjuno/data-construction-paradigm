# Experimental protocol v0.1

## Method
Start with individual phenomena. Do not assume that more modalities, direct observations, shared latent spaces, or masked learning are universally beneficial. Record counterexamples.

## World engine
W0: finite discrete states and configurable transition rules. W1: 2D bodies, collisions and fields. W2: coupled waves, heat and contact. W3: 3D multiphysics. W4: held-out families of generation laws. Keep ground truth separate from model inputs.

## Observation engine
Direct observations access simulator state through specified operators. Derived observations access only recorded source observations. Track provenance, precision, noise, dimensionality, cost and causal time. Distinguish observation-path independence, statistical independence, and information complementarity.

## Controlled groups
Compare 4 direct / 0 derived, 4/12, 8/8, 12/4 and 16/0. Shared base observations are required for nested information comparisons. Separately match total world information using exact finite-state enumeration; compare partitions, reversible transforms and random partitions. Vary modality counts independently of information and compute. Use independent and correlated observation noise as separate conditions.

## Learning
Compare next-element prediction, within-modality masking, cross-modality signal and latent prediction, and operation-result prediction. Compare equal per-modality weights, equal provenance-family weights and other loss designs. Include capacity-matched baselines and controls for auxiliary supervision. Avoid latent collapse and audit shortcuts.

## Evaluation
Measure mutual information and conditional entropy exactly where feasible; distinguish local Jacobian rank from global identifiability. Report state recovery, held-out observation prediction (operator specification provided), calibration, learning curves, sample counts and total compute. Hold out worlds, trajectories, laws and observation operators separately. For long-horizon tests compare sequential simulation, direct predictors and applicable fast exact algorithms. Report error and runtime at matched accuracy; no universal speedup claim.

## EXP-001 (provisional)
16-bit finite world; configurable transitions; 64 direct and at least 64 derived candidate operators; 16 active modalities; training horizons 1–16; evaluation horizons 32–65536. Five paired seeds for pilot variance estimation only. Audit exact observation partitions and leakage before training. Split by trajectories, initial states and law families. Count unique world samples, observations, bytes, tokens and generation/training/search compute separately.

## Decision rules
Pre-register primary metrics, practical effect thresholds, compute budgets, sample sizes and multiplicity correction after a separate pilot and before confirmatory evaluation. PASS: confidence interval lower bound exceeds the specified benefit threshold; FAIL: upper bound below it; otherwise UNCERTAIN. Report adverse effects, negative results, and per-world outcomes. No claim of equivalence from a nonsignificant result.

## Next phase (proposed)

R06: construct diverse direct and derived observation families of the same simulated phenomenon. Hold out complete families and compare zero-shot (target operator specified) with few-shot adaptation. Keep target labels out of pretraining, compare equal-budget controls, and audit shared source information. Measure the transfer matrix and its asymmetry.

Subsequent phase: choose an explicitly defined family of computational targets with expensive direct generation. Use only polynomial-time source modality generation under a declared size parameter. Compare scale-dependent accuracy and total cost with appropriate reference algorithms. Distinguish an expensive chosen algorithm from a proven complexity lower bound. See [research direction](RESEARCH_DIRECTION.md).

## Status
Initial protocol retained; preliminary experiments are archived in [results](RESULTS.md). The next phase is not executed. Confirmatory thresholds remain to be preregistered. Public results must distinguish proven conditional statements from empirical hypotheses.
