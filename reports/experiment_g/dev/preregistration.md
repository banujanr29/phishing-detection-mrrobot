# Experiment G Pre-Registration — Bounded Replay Memory (G-dev)

## Status

Pre-registered before G-dev execution. Single-knob causal test:
Experiment F corpus O ∪ R_t vs Experiment G corpus O ∪ R_t ∪ M_t.

## Research question

Does bounded replay memory from older adaptive history improve recent
generalization and reduce volatility without materially damaging historical F1?

## Comparison tier: tier_1_coupled_counterfactual

Deployment follows F-candidate DDAP only; G-candidate is counterfactual.

## Frozen stream

- Path: `data/external/deepurlbench/deepurlbench_external_frozen.parquet`
- SHA-256: `496adde22e57a4f7e5f0e90d5f534f2de4d47b6b701775b5fd6b80fe257e8640`
- G-dev prefix rows: 25000

- W = 10000
- M = 5000
- Algorithm = stratified_chronological_reservoir
- Replay seed = 42
- H = 500
- δ = 0.004945

## Primary endpoint

Paired mean ΔRecent F1 (G − F) with bootstrap 95% CI (B=2000, seed=42).
