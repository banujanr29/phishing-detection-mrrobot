# Experiment H Pre-Registration — Reduced Baseline Adaptation

## Research question

Does reducing redundant majority-class baseline dominance make adaptive
recent + replay samples more effective (training-corpus representation)?

## Primary comparison

H-Adaptive vs H-Baseline on matched temporal holdouts (H=500).

- O_reduced = 200,000 rows
- Sampling = C_unique_vector_aware_inverse_frequency, seed=42
- W = 10000, M = 5000
- Stability guard = historical F1 ≥ baseline − 0.03

## Bootstrap

B=2000, seed=42 on paired ΔRecent F1.

## Confound

Phishing prevalence increases from 6.13% to ~26.06% in O_reduced.
