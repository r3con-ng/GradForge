# GradForge Roadmap

GradForge is an educational scalar automatic-differentiation and neural-network project. The roadmap describes intended milestones, not promises or existing features. Scope may change as experiments and feedback reveal better priorities.

## Released

- [x] **v0.1.0 — Core Engine:** scalar reverse-mode autodiff, neural-network building blocks, optimizers, losses, initial visualizer, XOR example, and tests.
- [x] **v0.2.0 — Gradient Intelligence:** numerical gradient checking, optional PyTorch reference checks, and import/inspection of real exported computation graphs.

- [x] **v0.3.0 — Interactive Backpropagation:** step through forward and backward passes, inspect chain-rule contributions, and control playback.

- [x] **v0.4.0 — Dataset & Training Lab:** deterministic educational datasets, experiment controls, loss/metric charts, and reproducible training examples.
  - Published on GitHub on 2026-12-30 UTC (2026-12-31 IST). Implemented and verified: deterministic datasets (`gradforge.datasets`), deterministic training runner with seeded mini-batches, loss/accuracy metrics, schema v1 JSON history, reproducible examples, engine correctness fixes, live browser experiment controls, progress/final metrics, and SVG loss/accuracy charts with regression handling and Python-reference parity tests.
  - See the [release notes](docs/releases/v0.4.0.md) for the evidence and remaining limitations.

## Planned
- [ ] **v0.5.0 — Framework Expansion:** carefully selected additional operations, layers, serialization, and developer ergonomics based on user feedback.
  - A bounded, unapproved proposal is available in [docs/v0.5-framework-expansion-proposal.md](docs/v0.5-framework-expansion-proposal.md). Strict JSON model checkpoints are implemented on an unreleased draft branch; the next release version and remaining proposal scope are not approved.
- [ ] **v1.0.0 — Stable Learning API:** documented stability guarantees, comprehensive examples, compatibility policy, and a mature learning experience.

## Release criteria

A release should have a focused goal, tests for new behavior, updated documentation, a changelog entry, and a Git tag. Minor versions should add meaningful, backward-compatible capabilities. Bug fixes that do not add features should use patch versions (for example, 0.2.1). Breaking public API changes should be documented and reserved for an appropriate major-version transition.
