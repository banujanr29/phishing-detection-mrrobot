"""Prior-Preserving Adaptive Weighting (PPAW-Exact).

Authority: ``docs/Experiment_C_PPAW_Mathematical_Design.md``

Implements the exact Group × Class formulation

    w_i = λ_{g_i} · μ_{y_i}

with gauge λ_O = 1, μ_- = 1, solving for (λ_A, μ_+) so that the weighted
phishing prior equals π* and the adaptive weight share equals ρ*.

This module changes **only** sample weights. It does not drop, synthesise,
or duplicate rows, and does not alter FE, XGBoost hyperparameters, drift,
or promotion.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

import numpy as np
from scipy.optimize import brentq

logger = logging.getLogger(__name__)

PPAWBranch = Literal["ppaw_exact", "ppaw_class_only", "uniform"]

# Solver acceptance tolerance from Section 6 (ε = 10^{-6}).
_SOLVER_EPS: float = 1e-6
# Brent bracket lower bound (open at 0 per λ ∈ (0, λ_max]).
_LAMBDA_MIN: float = 1e-12


class PPAWDiagnostics(TypedDict):
    """Logging fields required by the PPAW specification (Section 10)."""

    n_original_pos: int
    n_original_neg: int
    n_adaptive_pos: int
    n_adaptive_neg: int
    n_original: int
    n_adaptive: int
    pi_star: float
    rho_star: float
    lambda_star: float | None
    mu_star: float | None
    lambda_original: float
    mu_legitimate: float
    weighted_phishing_prior: float
    adaptive_weight_share: float
    weight_mean: float
    weight_min: float
    weight_max: float
    weight_dynamism: float
    weight_dynamism_before_norm: float | None
    branch: PPAWBranch
    target_prior_match: bool
    target_adaptive_share_match: bool
    solver_abs_error: float | None
    enable_ppaw: bool


def _cell_counts(
    y_original: np.ndarray,
    y_adaptive: np.ndarray,
) -> tuple[int, int, int, int]:
    """Return (n_O+, n_O-, n_A+, n_A-)."""
    y_o = np.asarray(y_original, dtype=int).ravel()
    y_a = np.asarray(y_adaptive, dtype=int).ravel()
    n_o_pos = int(np.sum(y_o == 1))
    n_o_neg = int(np.sum(y_o == 0))
    n_a_pos = int(np.sum(y_a == 1))
    n_a_neg = int(np.sum(y_a == 0))
    return n_o_pos, n_o_neg, n_a_pos, n_a_neg


def _mu_of_lambda(
    lam: float,
    *,
    r_star: float,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
) -> float:
    """Equation (E1): μ(λ) = r* (n_O- + λ n_A-) / (n_O+ + λ n_A+)."""
    denom = n_o_pos + lam * n_a_pos
    if denom <= 0.0:
        raise ZeroDivisionError("E1 denominator is non-positive.")
    return float(r_star * (n_o_neg + lam * n_a_neg) / denom)


def _weighted_masses(
    lam: float,
    mu: float,
    *,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
) -> tuple[float, float]:
    """Return (W_A(λ), W_O(λ)) under gauge λ_O=1, μ_-=1."""
    w_a = lam * (mu * n_a_pos + n_a_neg)
    w_o = mu * n_o_pos + n_o_neg
    return float(w_a), float(w_o)


def _e2_residual(
    lam: float,
    *,
    r_star: float,
    rho_star: float,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
) -> float:
    """Residual of (E2): W_A(1-ρ*) - ρ* W_O."""
    mu = _mu_of_lambda(
        lam,
        r_star=r_star,
        n_o_pos=n_o_pos,
        n_o_neg=n_o_neg,
        n_a_pos=n_a_pos,
        n_a_neg=n_a_neg,
    )
    w_a, w_o = _weighted_masses(
        lam,
        mu,
        n_o_pos=n_o_pos,
        n_o_neg=n_o_neg,
        n_a_pos=n_a_pos,
        n_a_neg=n_a_neg,
    )
    return float(w_a * (1.0 - rho_star) - rho_star * w_o)


def _lambda_max(n_original: int, n_adaptive: int, rho_star: float) -> float:
    """Safeguarded upper bound from Section 4.2."""
    if n_adaptive <= 0:
        return 1e3
    ratio = (rho_star / (1.0 - rho_star)) * (n_original / n_adaptive)
    return float(max(ratio, 1e3))


def _assign_raw_weights(
    *,
    n_original: int,
    n_adaptive: int,
    y_original: np.ndarray,
    y_adaptive: np.ndarray,
    lambda_adaptive: float,
    mu_phishing: float,
) -> np.ndarray:
    """Equation (E3) row assignment with λ_O=1, μ_-=1."""
    y_o = np.asarray(y_original, dtype=int).ravel()
    y_a = np.asarray(y_adaptive, dtype=int).ravel()
    w = np.empty(n_original + n_adaptive, dtype=float)
    # Original block
    w[:n_original] = np.where(y_o == 1, mu_phishing, 1.0)
    # Adaptive block
    if n_adaptive:
        w[n_original:] = np.where(
            y_a == 1,
            lambda_adaptive * mu_phishing,
            lambda_adaptive,
        )
    return w


def _normalize_weights(w: np.ndarray) -> np.ndarray:
    """Equation (E4): mean(w̃) = 1. Preserves π̂_w and ρ̂_w."""
    mean_w = float(np.mean(w))
    if mean_w <= 0.0:
        raise ValueError("Cannot normalize non-positive mean weight.")
    return w / mean_w


def _realized_moments(
    weights: np.ndarray,
    *,
    n_original: int,
    y_all: np.ndarray,
) -> tuple[float, float]:
    """Return (weighted phishing prior, adaptive weight share)."""
    total = float(np.sum(weights))
    if total <= 0.0:
        return 0.0, 0.0
    pi_hat = float(np.sum(weights * (y_all == 1)) / total)
    rho_hat = float(np.sum(weights[n_original:]) / total) if len(weights) > n_original else 0.0
    return pi_hat, rho_hat


def _within_eps(value: float, target: float, eps: float = _SOLVER_EPS) -> bool:
    return abs(value - target) < eps


def _class_only_mu(
    *,
    r_star: float,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
) -> float | None:
    """Section 6.2 class-only prior repair: μ_+ with λ_A=λ_O=1."""
    denom = n_o_pos + n_a_pos
    if denom <= 0:
        return None
    return float(r_star * (n_o_neg + n_a_neg) / denom)


def _build_diagnostics(
    *,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
    pi_star: float,
    rho_star: float,
    lambda_star: float | None,
    mu_star: float | None,
    weights: np.ndarray,
    y_all: np.ndarray,
    n_original: int,
    branch: PPAWBranch,
    weight_dynamism_before_norm: float | None,
    solver_abs_error: float | None,
    enable_ppaw: bool,
) -> PPAWDiagnostics:
    pi_hat, rho_hat = _realized_moments(
        weights,
        n_original=n_original,
        y_all=y_all,
    )
    w_min = float(np.min(weights))
    w_max = float(np.max(weights))
    dynamism = float(w_max / w_min) if w_min > 0.0 else float("inf")
    prior_ok = _within_eps(pi_hat, pi_star)
    # Exact branch must hit ρ*; class-only / uniform need not.
    if branch == "ppaw_exact":
        share_ok = _within_eps(rho_hat, rho_star)
    else:
        share_ok = True
    return {
        "n_original_pos": n_o_pos,
        "n_original_neg": n_o_neg,
        "n_adaptive_pos": n_a_pos,
        "n_adaptive_neg": n_a_neg,
        "n_original": n_o_pos + n_o_neg,
        "n_adaptive": n_a_pos + n_a_neg,
        "pi_star": float(pi_star),
        "rho_star": float(rho_star),
        "lambda_star": None if lambda_star is None else float(lambda_star),
        "mu_star": None if mu_star is None else float(mu_star),
        "lambda_original": 1.0,
        "mu_legitimate": 1.0,
        "weighted_phishing_prior": pi_hat,
        "adaptive_weight_share": rho_hat,
        "weight_mean": float(np.mean(weights)),
        "weight_min": w_min,
        "weight_max": w_max,
        "weight_dynamism": dynamism,
        "weight_dynamism_before_norm": weight_dynamism_before_norm,
        "branch": branch,
        "target_prior_match": prior_ok,
        "target_adaptive_share_match": share_ok,
        "solver_abs_error": solver_abs_error,
        "enable_ppaw": bool(enable_ppaw),
    }


def _solve_lambda_star(
    *,
    r_star: float,
    rho_star: float,
    n_o_pos: int,
    n_o_neg: int,
    n_a_pos: int,
    n_a_neg: int,
    n_original: int,
    n_adaptive: int,
) -> tuple[float, float] | None:
    """Safeguarded Brent solve of (E2); returns (λ*, |residual|) or None."""
    lam_max = _lambda_max(n_original, n_adaptive, rho_star)

    def residual(lam: float) -> float:
        return _e2_residual(
            lam,
            r_star=r_star,
            rho_star=rho_star,
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
        )

    try:
        f_lo = residual(_LAMBDA_MIN)
        f_hi = residual(lam_max)
    except (ZeroDivisionError, ValueError, FloatingPointError):
        return None

    # Root must change sign on (0, λ_max]; otherwise try expanding hi.
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return None

    if f_lo == 0.0:
        lam_star = _LAMBDA_MIN
    elif f_hi == 0.0:
        lam_star = lam_max
    elif f_lo * f_hi > 0.0:
        # Expand upper bound a few times before declaring failure.
        expanded = lam_max
        found = False
        for _ in range(8):
            expanded *= 10.0
            try:
                f_hi = residual(expanded)
            except (ZeroDivisionError, ValueError, FloatingPointError):
                return None
            if not np.isfinite(f_hi):
                return None
            if f_lo * f_hi <= 0.0:
                lam_max = expanded
                found = True
                break
        if not found:
            return None
        try:
            lam_star = float(
                brentq(residual, _LAMBDA_MIN, lam_max, xtol=_SOLVER_EPS)
            )
        except ValueError:
            return None
    else:
        try:
            lam_star = float(
                brentq(residual, _LAMBDA_MIN, lam_max, xtol=_SOLVER_EPS)
            )
        except ValueError:
            return None

    if not (np.isfinite(lam_star) and lam_star > 0.0):
        return None

    abs_err = abs(residual(lam_star))
    # Convert residual to |W_A/W - ρ*| for the Section 6 acceptance check.
    try:
        mu = _mu_of_lambda(
            lam_star,
            r_star=r_star,
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
        )
        w_a, w_o = _weighted_masses(
            lam_star,
            mu,
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
        )
    except (ZeroDivisionError, ValueError, FloatingPointError):
        return None
    total = w_a + w_o
    if total <= 0.0:
        return None
    share_err = abs(w_a / total - rho_star)
    if share_err >= _SOLVER_EPS:
        return None
    return lam_star, float(share_err)


def compute_ppaw_sample_weights(
    y_original: np.ndarray,
    y_adaptive: np.ndarray,
    *,
    pi_star: float,
    rho_star: float = 0.15,
    min_adaptive_rows: int = 500,
    weight_dynamism_cap: float = 10_000.0,
    enable_ppaw: bool = True,
) -> tuple[np.ndarray, PPAWDiagnostics]:
    """Compute PPAW-Exact sample weights for ``original || adaptive`` order.

    Args:
        y_original: Binary labels for the original training block.
        y_adaptive: Binary labels for the adaptive block (may be empty).
        pi_star: Target weighted phishing prior π*.
        rho_star: Target adaptive weight share ρ*.
        min_adaptive_rows: n_A^min safeguard (Section 6.1).
        weight_dynamism_cap: κ before normalization (Section 6.1).
        enable_ppaw: When False, return uniform weights (Experiment A/B path).

    Returns:
        ``(weights, diagnostics)`` with ``mean(weights) == 1`` (except the
        all-empty edge case, which cannot occur for a valid retrain).
    """
    y_o = np.asarray(y_original, dtype=int).ravel()
    y_a = np.asarray(y_adaptive, dtype=int).ravel()
    n_original = int(y_o.size)
    n_adaptive = int(y_a.size)
    n_o_pos, n_o_neg, n_a_pos, n_a_neg = _cell_counts(y_o, y_a)
    y_all = np.concatenate([y_o, y_a]) if n_adaptive else y_o.copy()
    n = n_original + n_adaptive

    if n == 0:
        raise ValueError("PPAW requires a non-empty training membership.")

    if not enable_ppaw:
        weights = np.ones(n, dtype=float)
        diagnostics = _build_diagnostics(
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
            pi_star=float(pi_star),
            rho_star=float(rho_star),
            lambda_star=None,
            mu_star=None,
            weights=weights,
            y_all=y_all,
            n_original=n_original,
            branch="uniform",
            weight_dynamism_before_norm=1.0,
            solver_abs_error=None,
            enable_ppaw=False,
        )
        return weights, diagnostics

    if not (0.0 < float(pi_star) < 1.0):
        raise ValueError(f"pi_star must lie in (0, 1); got {pi_star!r}.")
    if not (0.0 < float(rho_star) < 1.0):
        raise ValueError(f"rho_star must lie in (0, 1); got {rho_star!r}.")

    r_star = float(pi_star / (1.0 - pi_star))

    # --- Section 6.1 safeguards → Section 6.2 fallback hierarchy ---
    empty_cell = min(n_o_pos, n_o_neg, n_a_pos, n_a_neg) == 0 and n_adaptive > 0
    # When adaptive is empty, cells involving A are empty by definition;
    # treat as safeguard (cannot solve dual-moment with n_A=0).
    adaptive_too_small = n_adaptive < int(min_adaptive_rows)
    use_exact = not (adaptive_too_small or empty_cell or n_adaptive == 0)

    lambda_star: float | None = None
    mu_star: float | None = None
    solver_abs_error: float | None = None
    branch: PPAWBranch = "ppaw_exact"
    raw: np.ndarray | None = None
    dynamism_before: float | None = None

    if use_exact:
        solved = _solve_lambda_star(
            r_star=r_star,
            rho_star=float(rho_star),
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
            n_original=n_original,
            n_adaptive=n_adaptive,
        )
        if solved is None:
            use_exact = False
            logger.info("PPAW solver failed; falling back to class-only repair.")
        else:
            lambda_star, solver_abs_error = solved
            try:
                mu_star = _mu_of_lambda(
                    lambda_star,
                    r_star=r_star,
                    n_o_pos=n_o_pos,
                    n_o_neg=n_o_neg,
                    n_a_pos=n_a_pos,
                    n_a_neg=n_a_neg,
                )
            except (ZeroDivisionError, ValueError, FloatingPointError):
                use_exact = False
                lambda_star = None
                mu_star = None
                solver_abs_error = None
                logger.info("PPAW μ(λ*) failed; falling back to class-only repair.")

    if use_exact and lambda_star is not None and mu_star is not None:
        raw = _assign_raw_weights(
            n_original=n_original,
            n_adaptive=n_adaptive,
            y_original=y_o,
            y_adaptive=y_a,
            lambda_adaptive=lambda_star,
            mu_phishing=mu_star,
        )
        w_min = float(np.min(raw))
        w_max = float(np.max(raw))
        dynamism_before = float(w_max / w_min) if w_min > 0.0 else float("inf")
        if dynamism_before > float(weight_dynamism_cap):
            use_exact = False
            raw = None
            logger.info(
                "PPAW dynamism %.6g exceeds cap %.6g; falling back to class-only.",
                dynamism_before,
                float(weight_dynamism_cap),
            )

    if use_exact and raw is not None:
        branch = "ppaw_exact"
        weights = _normalize_weights(raw)
    else:
        # Fallback 6.2.1 — class-only prior repair
        mu_co = _class_only_mu(
            r_star=r_star,
            n_o_pos=n_o_pos,
            n_o_neg=n_o_neg,
            n_a_pos=n_a_pos,
            n_a_neg=n_a_neg,
        )
        if mu_co is None:
            # Fallback 6.2.2 — uniform
            branch = "uniform"
            lambda_star = 1.0
            mu_star = 1.0
            raw = np.ones(n, dtype=float)
            dynamism_before = 1.0
            weights = raw.copy()
        else:
            branch = "ppaw_class_only"
            lambda_star = 1.0
            mu_star = mu_co
            raw = _assign_raw_weights(
                n_original=n_original,
                n_adaptive=n_adaptive,
                y_original=y_o,
                y_adaptive=y_a,
                lambda_adaptive=1.0,
                mu_phishing=mu_co,
            )
            w_min = float(np.min(raw))
            w_max = float(np.max(raw))
            dynamism_before = float(w_max / w_min) if w_min > 0.0 else float("inf")
            weights = _normalize_weights(raw)

    diagnostics = _build_diagnostics(
        n_o_pos=n_o_pos,
        n_o_neg=n_o_neg,
        n_a_pos=n_a_pos,
        n_a_neg=n_a_neg,
        pi_star=float(pi_star),
        rho_star=float(rho_star),
        lambda_star=lambda_star,
        mu_star=mu_star,
        weights=weights,
        y_all=y_all,
        n_original=n_original,
        branch=branch,
        weight_dynamism_before_norm=dynamism_before,
        solver_abs_error=solver_abs_error,
        enable_ppaw=True,
    )

    # Hard verification identities required by the Experiment C brief.
    if branch == "ppaw_exact":
        if not diagnostics["target_prior_match"]:
            raise RuntimeError(
                "PPAW-Exact failed prior identity: "
                f"π̂_w={diagnostics['weighted_phishing_prior']!r} vs "
                f"π*={pi_star!r}."
            )
        if not diagnostics["target_adaptive_share_match"]:
            raise RuntimeError(
                "PPAW-Exact failed adaptive-share identity: "
                f"ρ̂_w={diagnostics['adaptive_weight_share']!r} vs "
                f"ρ*={rho_star!r}."
            )
        if not _within_eps(diagnostics["weight_mean"], 1.0):
            raise RuntimeError(
                f"PPAW normalization failed: mean(w)={diagnostics['weight_mean']!r}."
            )
    elif branch == "ppaw_class_only":
        if not diagnostics["target_prior_match"]:
            raise RuntimeError(
                "PPAW class-only fallback failed prior identity: "
                f"π̂_w={diagnostics['weighted_phishing_prior']!r} vs "
                f"π*={pi_star!r}."
            )

    logger.info(
        "PPAW branch=%s | λ*=%s | μ*=%s | π̂_w=%.8f (π*=%.8f) | "
        "ρ̂_w=%.8f (ρ*=%.8f) | dynamism=%.6g",
        branch,
        f"{lambda_star:.8g}" if lambda_star is not None else "None",
        f"{mu_star:.8g}" if mu_star is not None else "None",
        diagnostics["weighted_phishing_prior"],
        pi_star,
        diagnostics["adaptive_weight_share"],
        rho_star,
        diagnostics["weight_dynamism"],
    )
    return weights, diagnostics


def ppaw_diagnostics_as_dict(diagnostics: PPAWDiagnostics) -> dict[str, Any]:
    """JSON-serialisable copy of PPAW diagnostics."""
    return {key: diagnostics[key] for key in diagnostics}  # type: ignore[misc]


__all__ = [
    "PPAWBranch",
    "PPAWDiagnostics",
    "compute_ppaw_sample_weights",
    "ppaw_diagnostics_as_dict",
]
