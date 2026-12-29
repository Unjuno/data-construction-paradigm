# Data Construction Paradigm (DCP)

A first-principles research project investigating how observation and data construction affect world representation learning, generalization, and computational extrapolation.

## Research principles

- Start from individual phenomena and their observable structure, not a presumed universal law.
- Distinguish direct observations of a world from representations derived from existing observations.
- Treat observation mechanisms, information partitioning, model architecture, and loss construction as experimental variables.
- Record failures and boundary conditions before generalizing.

## Established limits

A representation derived solely from an existing observation cannot distinguish world states that the original observation cannot distinguish. Under the corresponding Markov condition, derived representations cannot increase mutual information about the world beyond their source. This does not imply that direct observations always improve learning efficiency.

## Research hypotheses (unverified)

- Observation construction changes sample and compute efficiency even at matched world information.
- Cross-modality prediction can improve transfer to unseen observation mechanisms.
- Learning operation structure from short trajectories can improve long-horizon prediction and computational efficiency on suitable systems.

## Roadmap

1. Finite-world information and identifiability checks.
2. Configurable simulation and direct/derived observation engines.
3. Controlled learning experiments and loss ablations.
4. Held-out worlds, observation mechanisms, and long-horizon evaluation.
5. Automated modality construction and failure analysis.

See [experimental protocol](docs/EXPERIMENT_PLAN.md) for the initial design.

## Central research target

Investigate whether learning from modalities constructible within polynomial time can generalize to target modalities whose direct generation requires superpolynomial time under a specified computational process. Study the construction, partition, composition, and transfer of observations of the same phenomenon. See [research direction](docs/RESEARCH_DIRECTION.md).

## Status

Preliminary experiments EXP-001–007 and R01–R05 are recorded in [experiment results](docs/RESULTS.md). The cross-modality computational extrapolation hypothesis remains unverified. License selection is pending.
