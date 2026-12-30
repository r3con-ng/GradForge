# Changelog

All notable GradForge changes are documented here. Versions follow [Semantic Versioning](https://semver.org/): patch releases fix defects, minor releases add backward-compatible capabilities, and major releases may introduce breaking changes.

## [Unreleased]

### Added
- Deterministic training-lab runner (`gradforge.lab.run_experiment`) with seeded
  mini-batch shuffling, per-epoch loss and binary accuracy, and chart-ready
  schema v1 JSON history (`TrainingHistory`).
- Deterministic immutable educational datasets in `gradforge.datasets`: `xor`,
  `and_gate`, `or_gate`, and `linear_regression`.
- Reproducible training-lab examples for XOR classification
  (`examples/training_lab.py`) and linear-regression MSE
  (`examples/linear_regression.py`).
- Regression coverage for package-version consistency, engine correctness and
  optimizer updates.

### Fixed
- `Value.backward(reset=False)` now performs a fresh unit-seeded pass and adds its
  gradients to stored gradients instead of reusing stale upstream values.
- `check_gradients` starts from clean analytic gradients and restores parameter
  values and previous gradients even when an objective evaluation fails.
- Probability binary cross-entropy now documents clipping as part of its forward
  function and uses the clipped derivative (zero while clipping is active).
- Shared-path gradients and SGD/Momentum/Adam updates now have explicit regression
  coverage.

### Documentation
- Expanded the training-lab guide, documented built-in datasets and added a
  draft v0.4.0 release note with known limitations.
- Corrected stale trace-format and version references, reconciled README,
  ROADMAP and version history, and added a bounded v0.5 framework-expansion
  proposal (not approved or implemented).

### Validation
- 73 Python tests passed; 1 optional PyTorch module skipped (not installed).
- Ruff, four JavaScript tests, reproducible examples and wheel build/install
  checks passed.

### Release status
- v0.4.0 remains unreleased; package version stays `0.3.0` until release approval.
- Browser experiment controls and in-browser loss/metric charts are not yet
  implemented. Shipping v0.4.0 without them requires an explicit owner decision.

## [0.3.0] - 2026-12-17

### Added
- Deterministic versioned computation traces with operand-level derivative contributions.
- Interactive forward/backward playback, step navigation, timeline, and chain-rule inspection.
- Engine-generated sample and beginner gradient-checking walkthrough.

### Fixed
- Corrected built-in graph sample gradients and added engine-backed regression coverage.
- Reject malformed trace histories and oversized browser imports; preserve legacy graph inspection.

### Validation
- 26 Python tests passed; optional PyTorch module skipped (not installed).
- Four JavaScript tests, Ruff, syntax checks and Chromium playback smoke passed.

## [0.2.0] - 2026-12-14

### Added
- Central finite-difference gradient checker with per-parameter diagnostics.
- Optional PyTorch reference tests through the `reference` extra.
- JSON export of real computation graphs and browser-side graph import.
- Graph layout, node inspection, value/gradient display, and local JSON loading.

### Improved
- Gradient-check validation and safe restoration of parameter values.
- Documentation for gradient checking and graph visualization.
- Test coverage for numerical gradients, invalid inputs, and restoration on errors.

### Validation
- 15 tests passed; 1 optional PyTorch test module skipped because PyTorch was not installed.
- Ruff checks and JavaScript syntax check passed.
- Real graph JSON export and gradient-check smoke tests passed.

## [0.1.0] - 2026-12-14

### Added
- Scalar reverse-mode automatic differentiation engine.
- Iterative topological graph traversal.
- Arithmetic, power, exponential, logarithm, ReLU, tanh, and sigmoid operations.
- Neuron, Layer, MLP, and Sequential building blocks.
- SGD, Momentum, and Adam optimizers.
- Mean-squared-error and binary-cross-entropy losses.
- Initial browser-based computation graph visualizer.
- XOR training example, pytest suite, Ruff configuration, and GitHub Actions CI.

### Validation
- 11 tests passed.
- Ruff checks passed.
- XOR example trained to the expected classification outputs.

[0.2.0]: https://github.com/r3con-ng/GradForge/releases/tag/v0.2.0
[0.1.0]: https://github.com/r3con-ng/GradForge/releases/tag/v0.1.0

[0.3.0]: https://github.com/r3con-ng/GradForge/releases/tag/v0.3.0
