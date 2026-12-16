# MatScope research review

## Current status

MatScope is a useful undergraduate screening prototype: it can load CSVs, retrieve summary descriptors, fit composition-only regressors, compare grouped holdout/CV errors, rank compositions in an existing pool, and save model runs. It should be presented as a workflow demonstrator, not as an alloy design or property certification tool.

## Research validity limits

- The current bundled Materials Project and OQMD summary tables principally contain calculated stability, energy, density, and band-gap values. They do not supply experimental yield strength, tensile strength, Young's modulus, hardness, fatigue life, fracture toughness, or biocompatibility labels. Those targets cannot be learned from these rows unless a separate labeled dataset is added.
- Elemental fractions and atomic numbers omit crystal structure, phases, defects, processing, heat treatment, grain size, test temperature, and measurement protocol. For many engineering properties those variables dominate.
- R² depends strongly on target variance and split. Negative or low R² can be a truthful signal that composition-only models fail to generalize. Always show target units, label counts, distinct formula counts, MAE/RMSE, a baseline and the held-out parity/residual plot.
- Tree-to-tree spread is not a calibrated confidence interval. Treat it as a ranking cue only; calibration needs an untouched calibration split or repeated group-aware resampling.
- Random formula holdout tests interpolation to unseen formula strings, not necessarily extrapolation to unseen elements or alloy families. Add leave-one-element-system-out validation for claims of chemistry-space generalization.
- MP and OQMD values may differ in calculation settings and definitions. Preserve source IDs/settings and do not blindly pool mismatched targets.

## Recommended undergraduate scope

1. Choose one tractable, well-labeled target with units and consistent conditions. An elastic modulus dataset is more feasible than claiming strength from MP formation energies.
2. Build a provenance table: source, material ID, formula, structure/prototype, method, temperature, units, and license/citation.
3. Establish formula-only baselines, then add structure-aware descriptors and compare grouped validation.
4. Report MAE, RMSE, median absolute error, R², baseline scores, cross-validation dispersion, parity/residual plots, and sample/group counts. Add uncertainty calibration before using thresholds for decisions.
5. Validate against an independent published dataset with no overlap by material identity or composition family.
6. Use DFT only for a narrowly stated, physically meaningful observable and define structure, pseudopotential, functional, cutoff, k-point and convergence criteria. Elastic constants require a relaxed structure and stress/strain convergence; they do not directly provide experimental yield strength or hardness.

## Useful next additions

- Source-wise and element-wise fetch controls with progress and resume; deduplicate by database ID while keeping databases separate.
- Unit-aware target schema, dataset license/citation, missingness and duplicate reports.
- Mechanical-property CSV import with explicit units and test conditions; never infer those labels from unrelated DFT descriptors.
- Leave-one-system-out benchmark and uncertainty calibration; explain out-of-domain candidates.
- DFT request generation tied to a selected structure/material ID, pseudopotential provenance, and a reproducible convergence preset before enabling job execution.
- A concise mode for composition prediction and property constraints; researcher mode for data provenance, split design and full metric diagnostics.

## Suggested project claim

“An auditable materials-screening dashboard that compares composition-based ML baselines on selected materials datasets and prepares candidate calculations for later DFT validation.” Avoid claims of discovering a high-strength alloy until the target labels, validation, and experimental or DFT evidence support it.

## Compute-efficient DFT loop

The current dashboard adds an active-learning-style DFT batch queue. After candidate screening, it orders the constrained candidates by a simple combined percentile of (a) tree-to-tree prediction spread and (b) distance from compositions in the target model's training set. This favors candidates that may be informative to calculate next. It is deliberately a heuristic: the spread is uncalibrated, composition distance is a coarse novelty measure, and it does not estimate DFT wall time or guarantee improvement.

Recommended researcher loop: curate a target-specific labeled set → fit and group-validate → screen the finite candidate pool → queue a small diverse batch → calculate structures with a documented convergence protocol → append results with structure and calculation metadata → retrain and evaluate against a frozen holdout. Avoid repeated calculations for the same material ID/structure; formula-only deduplication does not detect polymorphs or ordering variants.

The UI reports formula-unit atom count as context only. Estimate actual compute cost from the relaxed cell size, symmetry, k-point mesh, plane-wave cutoffs, magnetic state, convergence behavior, and hardware after a pilot calculation. Record wall time per converged calculation locally before planning larger runs. The app currently prepares a JSON request and CSV queue; it does not create a Quantum ESPRESSO input or launch a calculation.
