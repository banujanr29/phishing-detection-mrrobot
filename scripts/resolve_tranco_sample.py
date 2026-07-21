"""Pilot-resolve 100 sampled Tranco training domains to canonical production URLs.

Measures wall-clock practicality of enriching bare Tranco domains with live
final URLs (HTTPS-first, HTTP fallback, follow redirects).

Writes artefacts under ``reports/tranco_url_resolution/``.
"""

from __future__ import annotations

import json
import logging
import socket
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
from requests.exceptions import (
    ConnectionError as ReqConnectionError,
    SSLError,
    Timeout,
    TooManyRedirects,
    RequestException,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "datasets" / "ml" / "train.csv"
OUT_DIR = ROOT / "reports" / "tranco_url_resolution"

SAMPLE_SIZE = 100
RNG_SEED = 42
CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 8.0
MAX_REDIRECTS = 10
USER_AGENT = (
    "Mozilla/5.0 (compatible; TrancoURLResolutionStudy/1.0; "
    "+https://github.com/local/phishing-detection-research)"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("tranco_url_resolution")


def classify_failure(exc: BaseException) -> str:
    """Map an exception to a coarse failure reason for reporting."""
    if isinstance(exc, Timeout):
        return "timeout"
    if isinstance(exc, SSLError):
        return "ssl_error"
    if isinstance(exc, TooManyRedirects):
        return "too_many_redirects"
    if isinstance(exc, ReqConnectionError):
        msg = str(exc).lower()
        if "nameresolutionerror" in msg or "getaddrinfo failed" in msg or "nodename" in msg:
            return "dns_failure"
        if "connection refused" in msg:
            return "connection_refused"
        if "timed out" in msg:
            return "timeout"
        return "connection_error"
    if isinstance(exc, socket.gaierror):
        return "dns_failure"
    if isinstance(exc, ssl.SSLError):
        return "ssl_error"
    if isinstance(exc, RequestException):
        return "request_error"
    return type(exc).__name__


def extract_url_parts(final_url: str) -> dict[str, Any]:
    parsed = urlparse(final_url)
    host = (parsed.hostname or "").lower()
    return {
        "final_uses_https": parsed.scheme.lower() == "https",
        "final_has_www": host.startswith("www."),
        "final_hostname": host,
        "final_path": parsed.path or "",
        "final_query": parsed.query or "",
    }


def resolve_one(domain: str, session: requests.Session) -> dict[str, Any]:
    """Resolve a bare domain to a final URL (HTTPS first, then HTTP)."""
    domain = str(domain).strip().lower()
    # Strip accidental path/scheme if any slipped into the sample.
    if "://" in domain:
        domain = urlparse(domain).hostname or domain
    domain = domain.split("/")[0]

    started = time.perf_counter()
    attempts: list[str] = [f"https://{domain}", f"http://{domain}"]
    last_reason = "unknown"
    tried_http_fallback = False

    for i, url in enumerate(attempts):
        if i == 1:
            tried_http_fallback = True
        try:
            resp = session.get(
                url,
                timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S),
                allow_redirects=True,
                stream=True,
            )
            # Consume minimally; we only need headers / final URL.
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            history_len = len(resp.history)
            final_url = str(resp.url)
            parts = extract_url_parts(final_url)
            success = 200 <= int(resp.status_code) < 400
            return {
                "original_domain": domain,
                "attempted_scheme": "https" if i == 0 else "http",
                "used_http_fallback": tried_http_fallback and i == 1,
                "final_url": final_url,
                "http_status": int(resp.status_code),
                "n_redirects": history_len,
                "response_time_ms": round(elapsed_ms, 3),
                "success": bool(success),
                "failure_reason": "" if success else f"http_status_{resp.status_code}",
                **parts,
            }
        except Exception as exc:  # noqa: BLE001
            last_reason = classify_failure(exc)
            # HTTPS failure → try HTTP; HTTP failure → stop.
            if i == 0:
                continue
            break

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "original_domain": domain,
        "attempted_scheme": "http" if tried_http_fallback else "https",
        "used_http_fallback": tried_http_fallback,
        "final_url": "",
        "http_status": None,
        "n_redirects": 0,
        "response_time_ms": round(elapsed_ms, 3),
        "success": False,
        "failure_reason": last_reason,
        "final_uses_https": False,
        "final_has_www": False,
        "final_hostname": "",
        "final_path": "",
        "final_query": "",
    }


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.2f} h"
    return f"{seconds / 86400:.2f} days"


def estimate_runtime(n: int, avg_s: float, workers: int, overhead: float = 1.15) -> dict[str, Any]:
    """Latency-dominated estimate with mild parallelisation overhead."""
    sequential_s = n * avg_s
    # Ideal speedup capped by worker count; apply overhead for contention/DNS.
    parallel_s = sequential_s / workers * overhead
    return {
        "n_domains": n,
        "workers": workers,
        "estimated_seconds": parallel_s,
        "estimated_human": format_duration(parallel_s),
        "overhead_factor": overhead,
    }


def write_runtime_estimates(
    *,
    stats: dict[str, Any],
    n_tranco: int,
    avg_s: float,
) -> None:
    seq = {
        1_000: estimate_runtime(1_000, avg_s, 1, overhead=1.0),
        10_000: estimate_runtime(10_000, avg_s, 1, overhead=1.0),
        n_tranco: estimate_runtime(n_tranco, avg_s, 1, overhead=1.0),
    }
    parallel_plans = {}
    for workers in (10, 25, 50):
        parallel_plans[workers] = {
            1_000: estimate_runtime(1_000, avg_s, workers),
            10_000: estimate_runtime(10_000, avg_s, workers),
            n_tranco: estimate_runtime(n_tranco, avg_s, workers),
        }

    per_hour_seq = 3600.0 / avg_s if avg_s > 0 else float("nan")
    # Realistic parallel throughput: workers / (avg * overhead)
    per_hour_10 = 3600.0 / (avg_s * 1.15 / 10) if avg_s > 0 else float("nan")
    per_hour_25 = 3600.0 / (avg_s * 1.15 / 25) if avg_s > 0 else float("nan")
    per_hour_50 = 3600.0 / (avg_s * 1.15 / 50) if avg_s > 0 else float("nan")

    success_rate = stats["success_rate"]
    timeout_rate = stats["timeout_rate"]
    total_s = stats["total_runtime_s"]

    # Research practicality heuristics (transparent thresholds).
    full_seq_h = seq[n_tranco]["estimated_seconds"] / 3600.0
    full_50_h = parallel_plans[50][n_tranco]["estimated_seconds"] / 3600.0
    enrich_entire_practical = full_50_h <= 24.0 and success_rate >= 0.70
    parallel_makes_feasible = full_seq_h > 8.0 and full_50_h <= 48.0
    reasonable_preprocess = success_rate >= 0.70 and full_50_h <= 48.0

    lines: list[str] = []
    lines.append("# Tranco Canonical URL Resolution — Runtime Estimates")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append(f"- Sample size: **{SAMPLE_SIZE}** Tranco training domains (seed={RNG_SEED})")
    lines.append(f"- Tranco training population: **{n_tranco:,}**")
    lines.append(
        f"- Probe policy: HTTPS first → HTTP fallback; follow redirects "
        f"(max {MAX_REDIRECTS}); connect timeout {CONNECT_TIMEOUT_S}s; "
        f"read timeout {READ_TIMEOUT_S}s"
    )
    lines.append("")
    lines.append("## Measured sample performance")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|------:|")
    lines.append(f"| Total wall-clock runtime | {format_duration(total_s)} ({total_s:.3f} s) |")
    lines.append(f"| Mean runtime / domain | {stats['mean_runtime_ms']:.1f} ms ({avg_s:.3f} s) |")
    lines.append(f"| Median runtime / domain | {stats['median_runtime_ms']:.1f} ms |")
    lines.append(f"| Min runtime / domain | {stats['min_runtime_ms']:.1f} ms |")
    lines.append(f"| Max runtime / domain | {stats['max_runtime_ms']:.1f} ms |")
    lines.append(f"| Success rate | {100 * success_rate:.1f}% |")
    lines.append(f"| Timeout rate | {100 * timeout_rate:.1f}% |")
    lines.append(f"| DNS failure rate | {100 * stats['dns_failure_rate']:.1f}% |")
    lines.append(f"| SSL error rate | {100 * stats['ssl_error_rate']:.1f}% |")
    lines.append(f"| Among successes: HTTPS final | {100 * stats['success_https_rate']:.1f}% |")
    lines.append(f"| Among successes: www in hostname | {100 * stats['success_www_rate']:.1f}% |")
    lines.append(f"| HTTP fallback used (any outcome) | {100 * stats['http_fallback_rate']:.1f}% |")
    lines.append("")
    lines.append(
        "Network latency dominates: each domain requires at least one TCP+TLS handshake "
        "(and often redirects). CPU feature engineering is negligible by comparison."
    )
    lines.append("")
    lines.append("## Extrapolated runtimes")
    lines.append("")
    lines.append(
        f"Estimates use measured mean per-domain time **{avg_s:.3f} s**. "
        "Parallel estimates apply a **1.15×** overhead factor for DNS/TLS contention "
        "and imperfect scaling (latency-dominated, not CPU-bound)."
    )
    lines.append("")
    lines.append("### Sequential (1 worker)")
    lines.append("")
    lines.append("| Scale | Estimated time |")
    lines.append("|------:|---------------:|")
    lines.append(f"| 1,000 | {seq[1_000]['estimated_human']} |")
    lines.append(f"| 10,000 | {seq[10_000]['estimated_human']} |")
    lines.append(f"| Full Tranco train ({n_tranco:,}) | {seq[n_tranco]['estimated_human']} |")
    lines.append("")
    lines.append("### Parallel")
    lines.append("")
    lines.append("| Scale | 10 workers | 25 workers | 50 workers |")
    lines.append("|------:|-----------:|-----------:|-----------:|")
    for scale in (1_000, 10_000, n_tranco):
        label = f"{scale:,}" if scale != n_tranco else f"Full ({n_tranco:,})"
        lines.append(
            f"| {label} | {parallel_plans[10][scale]['estimated_human']} | "
            f"{parallel_plans[25][scale]['estimated_human']} | "
            f"{parallel_plans[50][scale]['estimated_human']} |"
        )
    lines.append("")
    lines.append("## Throughput")
    lines.append("")
    lines.append("| Mode | Domains / hour (approx.) |")
    lines.append("|------|-------------------------:|")
    lines.append(f"| Sequential | {per_hour_seq:,.0f} |")
    lines.append(f"| 10 workers | {per_hour_10:,.0f} |")
    lines.append(f"| 25 workers | {per_hour_25:,.0f} |")
    lines.append(f"| 50 workers | {per_hour_50:,.0f} |")
    lines.append("")
    lines.append("## Research questions")
    lines.append("")
    lines.append(
        f"1. **Is enriching the entire Tranco dataset practical?** "
        f"{'**Marginally / conditionally yes**' if enrich_entire_practical else '**Not as a casual one-shot step; only as a planned batch job**'}. "
        f"Sequential full-set time ≈ **{format_duration(seq[n_tranco]['estimated_seconds'])}**; "
        f"with 50 workers ≈ **{format_duration(parallel_plans[50][n_tranco]['estimated_seconds'])}**. "
        f"Sample success rate was **{100 * success_rate:.1f}%**, so enrichment is incomplete even when online."
    )
    lines.append("")
    lines.append(
        f"2. **Would parallel execution make it feasible?** "
        f"{'**Yes**' if parallel_makes_feasible or full_50_h <= 24 else '**It helps substantially, but still requires a dedicated batch run**'}. "
        f"Speedup is roughly proportional to workers under latency dominance "
        f"(≈{50 / 1.15:.0f}× at 50 workers after overhead), cutting full-set time from "
        f"**{format_duration(seq[n_tranco]['estimated_seconds'])}** to "
        f"**{format_duration(parallel_plans[50][n_tranco]['estimated_seconds'])}**."
    )
    lines.append("")
    lines.append(
        f"3. **Approximately how many domains per hour?** "
        f"About **{per_hour_seq:,.0f}/h** sequential, "
        f"**{per_hour_25:,.0f}/h** with 25 workers, "
        f"**{per_hour_50:,.0f}/h** with 50 workers (latency-dominated estimate)."
    )
    lines.append("")
    lines.append(
        f"4. **Reasonable preprocessing step for this research project?** "
        f"{'**Yes, as an optional offline enrichment batch**' if reasonable_preprocess else '**Only for a subset, or as a cached offline artefact — not a blocking interactive preprocess**'}. "
        f"Given the earlier finding that bare Tranco vs full PhiUSIIL URLs drive much of the "
        f"representation shift, a one-time parallel resolve of Tranco (or a stratified subset) "
        f"is scientifically useful. It should be versioned, timestamped, and treated as "
        f"non-reproducible live-web metadata rather than a pure deterministic transform."
    )
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append(
        "- Do **not** resolve Tranco synchronously inside training/FE notebooks.\n"
        "- Prefer a **cached offline enrichment** job (25–50 workers), store "
        "`original_domain → final_url` with fetch timestamp.\n"
        "- For dissertation practicality: enrich a **pilot subset** (e.g. 10k–50k) first; "
        "scale to full Tranco only if pilot success rate and feature-shift reduction justify cost.\n"
        "- Always retain bare-domain features as a baseline arm for ablation."
    )
    lines.append("")

    (OUT_DIR / "runtime_estimates.md").write_text("\n".join(lines), encoding="utf-8")

    # Attach estimate block into timing json companion fields via return through stats mutate
    stats["estimates"] = {
        "sequential": {str(k): v for k, v in seq.items()},
        "parallel": {
            str(w): {str(k): v for k, v in plans.items()} for w, plans in parallel_plans.items()
        },
        "throughput_per_hour": {
            "sequential": per_hour_seq,
            "workers_10": per_hour_10,
            "workers_25": per_hour_25,
            "workers_50": per_hour_50,
        },
        "answers": {
            "enrich_entire_practical": enrich_entire_practical,
            "parallel_makes_feasible": parallel_makes_feasible or full_50_h <= 24,
            "reasonable_preprocess": reasonable_preprocess,
            "full_sequential_hours": full_seq_h,
            "full_50_workers_hours": full_50_h,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Tranco domains from %s", TRAIN_PATH)
    train = pd.read_csv(TRAIN_PATH, usecols=["url", "label", "source"], low_memory=False)
    tranco = train.loc[train["source"] == "Tranco", "url"].astype(str)
    n_tranco = int(len(tranco))
    sample = tranco.sample(n=SAMPLE_SIZE, random_state=RNG_SEED).tolist()
    logger.info("Sampled %d / %d Tranco domains", len(sample), n_tranco)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    session.max_redirects = MAX_REDIRECTS

    rows: list[dict[str, Any]] = []
    wall_started = time.perf_counter()
    for i, domain in enumerate(sample, start=1):
        row = resolve_one(domain, session)
        rows.append(row)
        if i % 10 == 0 or i == 1:
            logger.info(
                "[%d/%d] %s → success=%s status=%s time=%.0fms reason=%s",
                i,
                SAMPLE_SIZE,
                domain,
                row["success"],
                row["http_status"],
                row["response_time_ms"],
                row["failure_reason"] or "-",
            )
    total_s = time.perf_counter() - wall_started
    session.close()

    frame = pd.DataFrame(rows)
    frame.insert(0, "sample_index", range(1, len(frame) + 1))
    frame.to_csv(OUT_DIR / "resolved_sample.csv", index=False)

    times = frame["response_time_ms"].astype(float)
    success = frame["success"].astype(bool)
    reasons = frame["failure_reason"].fillna("").astype(str)
    succ = frame.loc[success]

    stats: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": SAMPLE_SIZE,
        "rng_seed": RNG_SEED,
        "n_tranco_train": n_tranco,
        "connect_timeout_s": CONNECT_TIMEOUT_S,
        "read_timeout_s": READ_TIMEOUT_S,
        "max_redirects": MAX_REDIRECTS,
        "total_runtime_s": total_s,
        "mean_runtime_ms": float(times.mean()),
        "median_runtime_ms": float(times.median()),
        "min_runtime_ms": float(times.min()),
        "max_runtime_ms": float(times.max()),
        "success_count": int(success.sum()),
        "success_rate": float(success.mean()),
        "timeout_rate": float(reasons.eq("timeout").mean()),
        "dns_failure_rate": float(reasons.eq("dns_failure").mean()),
        "ssl_error_rate": float(reasons.eq("ssl_error").mean()),
        "http_fallback_rate": float(frame["used_http_fallback"].mean()),
        "success_https_rate": float(succ["final_uses_https"].mean()) if len(succ) else float("nan"),
        "success_www_rate": float(succ["final_has_www"].mean()) if len(succ) else float("nan"),
        "failure_reason_counts": reasons[reasons != ""].value_counts().to_dict(),
        "mean_redirects_on_success": float(succ["n_redirects"].mean()) if len(succ) else float("nan"),
    }

    avg_s = stats["mean_runtime_ms"] / 1000.0
    write_runtime_estimates(stats=stats, n_tranco=n_tranco, avg_s=avg_s)

    (OUT_DIR / "timing_statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    logger.info(
        "Done | success=%.1f%% total=%.1fs mean=%.0fms → %s",
        100 * stats["success_rate"],
        total_s,
        stats["mean_runtime_ms"],
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
