# Changelog

All notable GradForge changes are documented here. Versions follow [Semantic Versioning](https://semver.org/): patch releases fix defects, minor releases add backward-compatible capabilities, and major releases may introduce breaking changes.

## [Unreleased]

### Added
- Deterministic training-lab runner (`gradforge.lab.run_experiment`) with seeded
  mini-batch shuffling, per-epoch loss and binary accuracy, and chart-ready
  schema v1 JSON history (`TrainingHistory`).
- Reproducible XOR training-lab example, documentation, and regression tests.

### Validation
- 68 Python tests passed; 1 optional PyTorch module skipped (not installed).
- Ruff, syntax checks, four JS tests and wheel build passed.
- Bandit reported zero issues in new code and three pre-existing low-severity
  B311 findings in `gradforge/nn.py`.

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
