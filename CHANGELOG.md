# Changelog

All notable GradForge changes are documented here. Versions follow [Semantic Versioning](https://semver.org/): patch releases fix defects, minor releases add backward-compatible capabilities, and major releases may introduce breaking changes.

## [Unreleased]

### Added
- Strict schema-v1 JSON model checkpoints for existing `MLP` and
  width-configured `Sequential` models, with deterministic serialization,
  bounded validation and atomic file replacement.
- A checkpoint guide and deterministic XOR train/save/reload/evaluate example.

## [0.4.0] — release candidate (unpublished)

### Added
- Deterministic training-lab runner (`gradforge.lab.run_experiment`) with seeded
  mini-batch shuffling, per-epoch loss and binary accuracy, and chart-ready
  schema v1 JSON history (`TrainingHistory`).
- Deterministic immutable educational datasets in `gradforge.datasets`: `xor`,
  `and_gate`, `or_gate`, and `linear_regression`.
- Reproducible training-lab examples for XOR classification
  (`examples/training_lab.py`) and linear-regression MSE
  (`examples/linear_regression.py`).
- Live browser training lab (`visualizer/lab.js`, `visualizer/lab-ui.js`):
  dependency-free in-browser scalar autograd runner, dataset/model/optimizer
  controls, validation and error states, reset/progress handling, final and
  best metrics, and accessible SVG loss/accuracy charts. Selected reference
  configurations match the Python runner's numerical results and schema v1
  history; regression runs omit accuracy with an explanation.
- Regression coverage for package-version consistency, engine correctness and
  optimizer updates, plus browser/Python parity and training-lab UI tests.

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
- Expanded the training-lab guide with the browser lab architecture, controls,
  bounds and Python parity contract; updated README, ROADMAP and the
  v0.4.0 release notes with verification evidence.
- Corrected stale trace-format and version references, reconciled README,
  ROADMAP and version history, and added a bounded v0.5 framework-expansion
  proposal (not approved or implemented).

### Validation
- 73 Python tests passed; 1 optional PyTorch module skipped (not installed).
- 19 JavaScript tests passed, including browser/Python deterministic parity,
  validation, chart rendering, reset/error handling and existing visualizer
  playback regressions.
- Ruff, reproducible examples, wheel build/install checks and browser smoke
  verification passed.

### Release status
- The feature-complete source package is versioned `0.4.0`. Tag, GitHub release,
  package publication and manual deployment remain
  pending owner approval. No release date is assigned until publication.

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
