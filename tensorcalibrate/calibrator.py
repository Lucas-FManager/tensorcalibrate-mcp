"""Pure-stdlib Out-of-Fold Isotonic PAVA Calibrator, Projected Simplex Multi-Miner
Ensembler, Paired Bootstrap 95% CI Evaluator & Latency-Cost Pareto Subnet Router.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    return sum((float(p) - int(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return ece


def _logit(p: float) -> float:
    x = _clip_prob(p, 1e-5)
    return math.log(x / (1.0 - x))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def fit_platt_scaling(probs: Sequence[float], labels: Sequence[int], *, steps: int = 120, lr: float = 0.08) -> Tuple[float, float]:
    """Fit 2-parameter regularized Platt sigmoid scaling on probabilities."""
    xs = [_logit(p) for p in probs]
    n = len(xs)
    if n == 0:
        return 1.0, 0.0
    a, b = 1.0, 0.0
    for _ in range(steps):
        ga = 0.0
        gb = 0.0
        for x, y in zip(xs, labels):
            err = _sigmoid(a * x + b) - int(y)
            ga += err * x
            gb += err
        a -= lr * (ga / n + 0.01 * (a - 1.0))
        b -= lr * (gb / n + 0.01 * b)
    return a, b


def fit_isotonic_pava(probs: Sequence[float], labels: Sequence[int]) -> List[Tuple[float, float]]:
    """Pool-Adjacent-Violators Algorithm (PAVA) returning monotone (x_max, y_hat) knots."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    pairs = sorted(zip([float(p) for p in probs], [float(y) for y in labels]), key=lambda t: t[0])
    # Blocks: [sum_y, count, x_min, x_max]
    blocks: List[List[float]] = []
    for x, y in pairs:
        blocks.append([y, 1.0, x, x])
        while len(blocks) >= 2:
            b1 = blocks[-2]
            b2 = blocks[-1]
            if (b1[0] / b1[1]) > (b2[0] / b2[1]):
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[3] = b2[3]
                blocks.pop()
            else:
                break
    return [(b[3], _clip_prob(b[0] / b[1], 1e-4)) for b in blocks]


def apply_isotonic_pava(knots: Sequence[Tuple[float, float]], probs: Sequence[float]) -> List[float]:
    if not knots:
        return [_clip_prob(p, 1e-4) for p in probs]
    out: List[float] = []
    for p in probs:
        x = float(p)
        pred = knots[-1][1]
        for x_max, y_hat in knots:
            if x <= x_max:
                pred = y_hat
                break
        out.append(pred)
    return out


def project_to_simplex(vec: Sequence[float]) -> List[float]:
    """Euclidean projection onto the probability simplex {w >= 0, sum w = 1}."""
    n = len(vec)
    if n == 0:
        return []
    u = sorted([float(x) for x in vec], reverse=True)
    cssv = 0.0
    rho = -1
    for i in range(n):
        cssv += u[i]
        t = (cssv - 1.0) / (i + 1)
        if u[i] - t > 0:
            rho = i
    theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
    return [max(0.0, float(x) - theta) for x in vec]


def fit_simplex_miner_weights(
    miner_probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    lr: float = 0.75,
    steps: int = 450,
    l2_diversity: float = 0.001,
) -> List[float]:
    """Fit non-negative simplex weights minimizing Brier loss + mild diversity penalty."""
    m = len(miner_probs)
    if m == 0:
        raise ValueError("miner_probs must be non-empty")
    n = len(labels)
    if n == 0 or any(len(col) != n for col in miner_probs):
        raise ValueError("each miner column must match len(labels)")

    w = [1.0 / m] * m
    uniform = 1.0 / m
    for step in range(steps):
        grad = [0.0] * m
        for i in range(n):
            blend = sum(w[j] * miner_probs[j][i] for j in range(m))
            err = blend - labels[i]
            for j in range(m):
                grad[j] += (2.0 / n) * err * miner_probs[j][i]
        for j in range(m):
            grad[j] += 2.0 * l2_diversity * (w[j] - uniform)
        eta = lr / (1.0 + 0.015 * step)
        w = project_to_simplex([w[j] - eta * grad[j] for j in range(m)])
    return w


def paired_bootstrap_ci(
    baseline_losses: Sequence[float],
    upgraded_losses: Sequence[float],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for loss reduction (baseline - upgraded > 0 means improvement)."""
    n = len(baseline_losses)
    if n == 0 or len(upgraded_losses) != n:
        raise ValueError("loss arrays must be non-empty and equal length")
    diffs = [float(b) - float(u) for b, u in zip(baseline_losses, upgraded_losses)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    samples: List[float] = []
    win_count = 0
    for _ in range(max(50, n_boot)):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
        if s > 0.0:
            win_count += 1
    samples.sort()
    lo_idx = int(0.025 * (len(samples) - 1))
    hi_idx = int(0.975 * (len(samples) - 1))
    return {
        "mean_improvement": round(mean_diff, 6),
        "ci95_low": round(samples[lo_idx], 6),
        "ci95_high": round(samples[hi_idx], 6),
        "win_prob": round(win_count / len(samples), 4),
    }


def calibrate_multi_miner_ensemble(
    miner_probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    miner_names: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    dedup_corr_threshold: float = 0.995,
) -> Dict[str, Any]:
    """Run leak-free K-fold OOF simplex ensembling + Isotonic PAVA calibration.

    Automatically filters near-duplicate sybil miner columns before fitting weights
    so a copied miner cannot steal ensemble weight.
    """
    m = len(miner_probs)
    n = len(labels)
    names = list(miner_names) if miner_names and len(miner_names) == m else [f"miner_{i}" for i in range(m)]
    if m < 2 or n < 10:
        raise ValueError("requires >= 2 miners and >= 10 labeled samples")

    # Sybil / duplicate response filter
    active_idxs: List[int] = []
    dropped_sybils: List[Dict[str, Any]] = []
    for i in range(m):
        is_dup = False
        for j in active_idxs:
            mean_abs_diff = sum(abs(miner_probs[i][k] - miner_probs[j][k]) for k in range(n)) / n
            if mean_abs_diff <= (1.0 - dedup_corr_threshold):
                is_dup = True
                dropped_sybils.append({"dropped": names[i], "duplicate_of": names[j], "mad": round(mean_abs_diff, 6)})
                break
        if not is_dup:
            active_idxs.append(i)

    # Naive equal-weight average across all miners (standard validator baseline)
    baseline_oof = [sum(miner_probs[j][i] for j in range(m)) / m for i in range(n)]
    upgraded_oof = [0.0] * n
    fold_weights: List[List[float]] = []

    k_folds = max(2, min(n_folds, n // 3))
    for f in range(k_folds):
        val_idx = [i for i in range(n) if i % k_folds == f]
        tr_idx = [i for i in range(n) if i % k_folds != f]

        tr_cols = [[miner_probs[j][i] for i in tr_idx] for j in active_idxs]
        tr_y = [labels[i] for i in tr_idx]
        w = fit_simplex_miner_weights(tr_cols, tr_y)
        fold_weights.append(w)

        tr_blend = [sum(w[pos] * miner_probs[j][i] for pos, j in enumerate(active_idxs)) for i in tr_idx]
        knots = fit_isotonic_pava(tr_blend, tr_y)
        platt_a, platt_b = fit_platt_scaling(tr_blend, tr_y)

        val_blend = [sum(w[pos] * miner_probs[j][i] for pos, j in enumerate(active_idxs)) for i in val_idx]
        # Finite-sample adaptive Platt+PAVA shrinkage (prevents step-function variance on small validator folds)
        pava_weight = min(0.5, max(0.0, (len(tr_idx) - 250) / 500.0))
        val_pava = apply_isotonic_pava(knots, val_blend)
        val_platt = [_sigmoid(platt_a * _logit(p) + platt_b) for p in val_blend]
        val_cal = [
            _clip_prob(pava_weight * p_iso + (1.0 - pava_weight) * p_pl, 1e-4)
            for p_iso, p_pl in zip(val_pava, val_platt)
        ]
        for idx, p_cal in zip(val_idx, val_cal):
            upgraded_oof[idx] = p_cal

    avg_w = [sum(fw[pos] for fw in fold_weights) / len(fold_weights) for pos in range(len(active_idxs))]
    weights_map = {names[j]: round(avg_w[pos], 5) for pos, j in enumerate(active_idxs)}
    for d in dropped_sybils:
        weights_map[d["dropped"]] = 0.0

    b_brier = brier_score(baseline_oof, labels)
    u_brier = brier_score(upgraded_oof, labels)
    b_ece = expected_calibration_error(baseline_oof, labels)
    u_ece = expected_calibration_error(upgraded_oof, labels)

    b_losses = [(baseline_oof[i] - labels[i]) ** 2 for i in range(n)]
    u_losses = [(upgraded_oof[i] - labels[i]) ** 2 for i in range(n)]
    boot = paired_bootstrap_ci(b_losses, u_losses)

    return {
        "ok": True,
        "samples": n,
        "total_miners": m,
        "active_unique_miners": len(active_idxs),
        "dropped_sybils": dropped_sybils,
        "learned_simplex_weights": weights_map,
        "metrics": {
            "baseline_brier": round(b_brier, 6),
            "calibrated_oof_brier": round(u_brier, 6),
            "brier_delta": round(b_brier - u_brier, 6),
            "baseline_ece": round(b_ece, 6),
            "calibrated_oof_ece": round(u_ece, 6),
            "ece_reduction_pct": round(((b_ece - u_ece) / max(b_ece, 1e-9)) * 100.0, 2),
        },
        "paired_bootstrap_ci95": boot,
    }


DEFAULT_SUBNET_MINERS: List[Dict[str, Any]] = [
    {"uid": 101, "subnet_id": 1, "name": "SN1-AlphaLLM", "quality": 0.91, "latency_ms": 420, "cost_usd_1k": 0.14},
    {"uid": 102, "subnet_id": 1, "name": "SN1-FastRouter", "quality": 0.82, "latency_ms": 145, "cost_usd_1k": 0.05},
    {"uid": 201, "subnet_id": 8, "name": "SN8-VantaQuant", "quality": 0.89, "latency_ms": 210, "cost_usd_1k": 0.09},
    {"uid": 202, "subnet_id": 8, "name": "SN8-LagCopier", "quality": 0.64, "latency_ms": 620, "cost_usd_1k": 0.12},
    {"uid": 301, "subnet_id": 18, "name": "SN18-CortexCal", "quality": 0.88, "latency_ms": 290, "cost_usd_1k": 0.08},
    {"uid": 302, "subnet_id": 18, "name": "SN18-BudgetNode", "quality": 0.76, "latency_ms": 195, "cost_usd_1k": 0.03},
    {"uid": 401, "subnet_id": 64, "name": "SN64-ChutesGPU", "quality": 0.93, "latency_ms": 180, "cost_usd_1k": 0.07},
    {"uid": 402, "subnet_id": 64, "name": "SN64-SlowHeavy", "quality": 0.94, "latency_ms": 980, "cost_usd_1k": 0.31},
]


def route_pareto_miners(
    candidates: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    max_latency_ms: float = 350.0,
    max_cost_usd_1k: float = 0.15,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Select Pareto-optimal miners maximizing quality per latency/cost under SLA caps."""
    pool = list(candidates) if candidates else list(DEFAULT_SUBNET_MINERS)
    feasible = [
        c
        for c in pool
        if float(c["latency_ms"]) <= max_latency_ms and float(c["cost_usd_1k"]) <= max_cost_usd_1k
    ]

    # Compute Pareto frontier on (quality↑, latency↓, cost↓)
    frontier: List[Dict[str, Any]] = []
    for a in feasible:
        dominated = False
        for b in feasible:
            if b is a:
                continue
            ge_all = (
                float(b["quality"]) >= float(a["quality"])
                and float(b["latency_ms"]) <= float(a["latency_ms"])
                and float(b["cost_usd_1k"]) <= float(a["cost_usd_1k"])
            )
            gt_one = (
                float(b["quality"]) > float(a["quality"])
                or float(b["latency_ms"]) < float(a["latency_ms"])
                or float(b["cost_usd_1k"]) < float(a["cost_usd_1k"])
            )
            if ge_all and gt_one:
                dominated = True
                break
        if not dominated:
            frontier.append(a)

    # Utility rank for top_k selection
    def _utility(item: Dict[str, Any]) -> float:
        q = float(item["quality"])
        lat_pen = 0.18 * (float(item["latency_ms"]) / max(max_latency_ms, 1.0))
        cost_pen = 0.12 * (float(item["cost_usd_1k"]) / max(max_cost_usd_1k, 1e-6))
        return round(q - lat_pen - cost_pen, 5)

    ranked = sorted(frontier, key=_utility, reverse=True)
    selected = [{**item, "utility_score": _utility(item)} for item in ranked[: max(1, top_k)]]
    return {
        "ok": True,
        "constraints": {"max_latency_ms": max_latency_ms, "max_cost_usd_1k": max_cost_usd_1k},
        "total_candidates": len(pool),
        "feasible_count": len(feasible),
        "pareto_frontier_count": len(frontier),
        "selected_miners": selected,
    }


def make_synthetic_calibration_dataset(n_samples: int = 400, seed: int = 2026) -> Dict[str, Any]:
    """Generate a reproducible miscalibrated multi-miner prediction dataset + sybil clone."""
    rng = random.Random(seed)
    labels: List[int] = []
    logits: List[float] = []
    for _ in range(n_samples):
        z = rng.gauss(0.0, 1.65)
        p_true = 1.0 / (1.0 + math.exp(-z))
        y = 1 if rng.random() < p_true else 0
        logits.append(z)
        labels.append(y)

    def _sig(x: float) -> float:
        return max(0.005, min(0.995, 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, x))))))

    # Overconfident good miner, noisy miner, inverted-bias miner, sybil clone of miner 0
    m0 = [_sig(z * 1.9 + rng.gauss(0.0, 0.35)) for z in logits]
    m1 = [_sig(z * 1.15 + rng.gauss(0.0, 0.75)) for z in logits]
    m2 = [_sig(z * 0.4 + 0.9 + rng.gauss(0.0, 0.9)) for z in logits]
    m3 = [_sig(z * -0.35 + rng.gauss(0.0, 0.8)) for z in logits]
    m4_sybil = [max(0.005, min(0.995, x + rng.gauss(0.0, 0.0008))) for x in m0]

    return {
        "miner_names": ["miner_alpha_overconf", "miner_beta_balanced", "miner_gamma_biased", "miner_delta_noisy", "miner_sybil_clone"],
        "miner_probs": [m0, m1, m2, m3, m4_sybil],
        "labels": labels,
    }
