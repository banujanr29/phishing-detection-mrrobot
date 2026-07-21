# Tranco Canonical URL Resolution — Runtime Estimates

- Generated (UTC): `2026-07-21T17:13:20.610308+00:00`
- Sample size: **100** Tranco training domains (seed=42)
- Tranco training population: **798,749**
- Probe policy: HTTPS first → HTTP fallback; follow redirects (max 10); connect timeout 5.0s; read timeout 8.0s

## Measured sample performance

| Metric | Value |
|--------|------:|
| Total wall-clock runtime | 4.9 min (293.903 s) |
| Mean runtime / domain | 2938.9 ms (2.939 s) |
| Median runtime / domain | 1530.8 ms |
| Min runtime / domain | 62.9 ms |
| Max runtime / domain | 22148.3 ms |
| Success rate | 68.0% |
| Timeout rate | 7.0% |
| DNS failure rate | 11.0% |
| SSL error rate | 0.0% |
| Among successes: HTTPS final | 94.1% |
| Among successes: www in hostname | 29.4% |
| HTTP fallback used (any outcome) | 25.0% |

Network latency dominates: each domain requires at least one TCP+TLS handshake (and often redirects). CPU feature engineering is negligible by comparison.

## Extrapolated runtimes

Estimates use measured mean per-domain time **2.939 s**. Parallel estimates apply a **1.15×** overhead factor for DNS/TLS contention and imperfect scaling (latency-dominated, not CPU-bound).

### Sequential (1 worker)

| Scale | Estimated time |
|------:|---------------:|
| 1,000 | 49.0 min |
| 10,000 | 8.16 h |
| Full Tranco train (798,749) | 27.17 days |

### Parallel

| Scale | 10 workers | 25 workers | 50 workers |
|------:|-----------:|-----------:|-----------:|
| 1,000 | 5.6 min | 2.3 min | 1.1 min |
| 10,000 | 56.3 min | 22.5 min | 11.3 min |
| Full (798,749) | 3.12 days | 1.25 days | 15.00 h |

## Throughput

| Mode | Domains / hour (approx.) |
|------|-------------------------:|
| Sequential | 1,225 |
| 10 workers | 10,652 |
| 25 workers | 26,629 |
| 50 workers | 53,259 |

## Research questions

1. **Is enriching the entire Tranco dataset practical?** **Not as a casual one-shot step; only as a planned batch job**. Sequential full-set time ≈ **27.17 days**; with 50 workers ≈ **15.00 h**. Sample success rate was **68.0%**, so enrichment is incomplete even when online.

2. **Would parallel execution make it feasible?** **Yes**. Speedup is roughly proportional to workers under latency dominance (≈43× at 50 workers after overhead), cutting full-set time from **27.17 days** to **15.00 h**.

3. **Approximately how many domains per hour?** About **1,225/h** sequential, **26,629/h** with 25 workers, **53,259/h** with 50 workers (latency-dominated estimate).

4. **Reasonable preprocessing step for this research project?** **Only for a subset, or as a cached offline artefact — not a blocking interactive preprocess**. Given the earlier finding that bare Tranco vs full PhiUSIIL URLs drive much of the representation shift, a one-time parallel resolve of Tranco (or a stratified subset) is scientifically useful. It should be versioned, timestamped, and treated as non-reproducible live-web metadata rather than a pure deterministic transform.

## Recommendation

- Do **not** resolve Tranco synchronously inside training/FE notebooks.
- Prefer a **cached offline enrichment** job (25–50 workers), store `original_domain → final_url` with fetch timestamp.
- For dissertation practicality: enrich a **pilot subset** (e.g. 10k–50k) first; scale to full Tranco only if pilot success rate and feature-shift reduction justify cost.
- Always retain bare-domain features as a baseline arm for ablation.
