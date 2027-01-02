# Version History

This page explains the intended progression of GradForge. For exact source-code changes, use the linked GitHub comparisons and release pages.

| Version | Theme | What changed | GitHub |
| --- | --- | --- | --- |
| [0.1.0](releases/v0.1.0.md) | Core Engine | First usable scalar autodiff and neural-network learning foundation. | [Release](https://github.com/r3con-ng/GradForge/releases/tag/v0.1.0) |
| [0.2.0](releases/v0.2.0.md) | Gradient Intelligence | Adds numerical gradient validation and real computation-graph import/inspection. | [Release](https://github.com/r3con-ng/GradForge/releases/tag/v0.2.0) |
| [0.3.0](releases/v0.3.0.md) | Interactive Backpropagation | Engine-backed forward and backward trace playback. | [Release](https://github.com/r3con-ng/GradForge/releases/tag/v0.3.0) |
| [0.4.0](releases/v0.4.0.md) | Dataset & Training Lab | Deterministic datasets, training runner, loss/accuracy history and JSON export, plus live browser experiment controls and SVG loss/accuracy charts with Python parity verified for selected configurations. | [Release](https://github.com/r3con-ng/GradForge/releases/tag/v0.4.0) |

## How the versions build on each other

- **0.1.0 answers:** Can GradForge build a computation graph and train a tiny neural network?
- **0.2.0 answers:** Can we independently check gradients and inspect graphs produced by the actual engine?
- **0.3.0 answers:** Can learners follow each forward and backward step and understand where gradients come from?
- **0.4.0 answers:** Can learners run reproducible training experiments in Python or directly in the browser and inspect loss/accuracy history with charts? Published on GitHub on 2026-12-30 UTC (2026-12-31 IST).

Each release builds on the same project history. Older versions remain available through Git tags and GitHub Releases; the repository does not need duplicate version folders.
