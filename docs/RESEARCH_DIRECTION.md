# Research direction / 研究目的

## Central question

Can a model generalize across observation mechanisms, including from modalities constructible in polynomial time to target modalities whose direct construction takes superpolynomial time under a specified computational process?

多項式時間以内に構成できるモダリティ群を学習することで、直接構成に超多項式時間を要する対象モダリティへ汎化できるか。その成立条件、限界、必要なデータ構成を実験によって調べる。

## First principles

- A modality is an information channel or representation of a specified phenomenon, including its observation mechanism, constraints, precision, and temporal extent.
- Direct and derived modalities, transformations, resolution, masking, division, composition and absence may all be experimental variables. Use the same underlying world or problem instance for controlled comparisons.
- Model architecture, available learning budget, and task may affect which configurations are useful. Treat these dependencies as hypotheses.
- Measure cross-modality transfer, including asymmetric transfer, to held-out strengths, mechanisms and compositions. Separate zero-shot prediction with the target specification supplied from few-shot adaptation and other forms of transfer.
- A derived modality cannot recover information absent from its source without additional information or assumptions. Equal information does not imply equal finite-budget learnability.

## Computational extrapolation

Specify input size, source observation construction algorithms, target definition and reference algorithm, encoding and output size. Distinguish predicting a long trajectory, approximating a computationally expensive quantity, generating exact results on a distribution, and a worst-case complexity guarantee.

For each target, audit leakage, source construction time, pretraining and search costs, inference and verification costs, and accuracy. Hold out target labels for zero-shot tests, and report few-shot adaptation separately. Vary instance size and distribution. Compare source-only training, matched single-modality and multi-modality baselines, untrained controls, and existing algorithms (including efficient exact or approximate algorithms where applicable). Use exhaustive evaluation labels only where feasible, and never include them in source training. Evaluate whether an empirical advantage persists at larger sizes.

A superpolynomial reference algorithm does not establish a lower bound for the problem. An empirical success does not prove a general polynomial-time exact algorithm or settle P versus NP. No such claim has been established.

## Status

EXP-001–007 and R01–R05 are preliminary studies, principally about identifiability, representation and finite-budget learning. The main cross-modality and computational extrapolation hypothesis remains unverified.

See [experiment results](RESULTS.md) and [experimental protocol](EXPERIMENT_PLAN.md).
