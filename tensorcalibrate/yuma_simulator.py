"""Pure-stdlib Stake-Weighted Yuma Consensus, alpha-Liquid Bond EMA Simulator,
and Monte-Carlo Weight-Copying / Cabal Collusion Detector for Bittensor Subnets.

Implements the core mathematical mechanics of Bittensor Yuma Consensus:
  - Row-normalized validator weights W[v, m] >= 0, sum_m W[v, m] <= 1
  - Stake-weighted consensus clipping threshold kappa (default 0.5)
  - Consensus weight C_m = weighted_quantile(W[:, m], stake, 1 - kappa)
  - Clipped weights W_bar[v, m] = min(W[v, m], C_m)
  - Miner incentive I_m proportional to sum_v S_v * W_bar[v, m]
  - Liquid bond EMA update B_{v,m}^{(t)} = (1 - alpha_{v,m}) B_{v,m}^{(t-1)} + alpha_{v,m} * delta_B_{v,m}
  - Validator dividends D_v proportional to sum_m B_{v,m} * I_m
  - Monte-Carlo weight-copying & cabal lag detection (cosine + Spearman lag-k correlation,
    stake-clipping boundary excess, emission distortion in bps, and sybil cluster scoring)
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _normalize_row(row: Sequence[float]) -> List[float]:
    vals = [max(0.0, float(x)) for x in row]
    s = sum(vals)
    if s <= 0.0:
        return [0.0 for _ in vals]
    return [x / s for x in vals]


def _normalize_vec(vec: Sequence[float]) -> List[float]:
    vals = [max(0.0, float(x)) for x in vec]
    s = sum(vals)
    if s <= 0.0:
        n = len(vals)
        return [1.0 / n for _ in range(n)] if n else []
    return [x / s for x in vals]


def _weighted_consensus_threshold(values: Sequence[float], stakes: Sequence[float], kappa: float) -> float:
    """Weighted kappa-quantile matching Bittensor Yuma Consensus clipping threshold.

    Finds the highest weight w such that at least `kappa` fraction of total validator stake
    assigns weight >= w to the miner.
    """
    if not values or not stakes:
        return 0.0
    pairs = sorted(zip(values, stakes), key=lambda p: p[0], reverse=True)
    total_stake = sum(s for _, s in pairs)
    if total_stake <= 0.0:
        return 0.0
    acc = 0.0
    target = kappa * total_stake
    for w, s in pairs:
        acc += s
        if acc >= target - 1e-12:
            return float(w)
    return float(pairs[-1][0])


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _ranks(vec: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(vec), key=lambda p: p[1])
    ranks = [0.0] * len(vec)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    ra = _ranks(a)
    rb = _ranks(b)
    ma = sum(ra) / len(ra)
    mb = sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / math.sqrt(va * vb)))


def simulate_yuma_consensus(
    stakes: Sequence[float],
    weights: Sequence[Sequence[float]],
    *,
    kappa: float = 0.5,
    bond_alpha: float = 0.1,
    liquid_alpha_enabled: bool = True,
    alpha_high: float = 0.9,
    alpha_low: float = 0.1,
    prev_bonds: Optional[Sequence[Sequence[float]]] = None,
    emission_tao_per_tempo: float = 1.0,
) -> Dict[str, Any]:
    """Run one deterministic epoch of stake-weighted Yuma Consensus."""
    n_val = len(stakes)
    if n_val == 0:
        raise ValueError("stakes must be non-empty")
    if len(weights) != n_val:
        raise ValueError("weights row count must match len(stakes)")
    n_miners = len(weights[0]) if weights else 0
    if n_miners == 0 or any(len(r) != n_miners for r in weights):
        raise ValueError("weights must be a non-empty rectangular matrix")

    k = max(0.05, min(0.95, float(kappa)))
    s_norm = _normalize_vec(stakes)
    w_norm = [_normalize_row(r) for r in weights]

    # Consensus clipping threshold C_m for each miner
    consensus = [
        _weighted_consensus_threshold([w_norm[v][m] for v in range(n_val)], s_norm, k)
        for m in range(n_miners)
    ]

    # Clipped weights W_bar[v, m] = min(W[v, m], C_m)
    clipped = [[min(w_norm[v][m], consensus[m]) for m in range(n_miners)] for v in range(n_val)]

    # Pre-incentive & final miner incentives I_m
    raw_incentive = [sum(s_norm[v] * clipped[v][m] for v in range(n_val)) for m in range(n_miners)]
    incentives = _normalize_vec(raw_incentive)

    # Compute instant bond delta proportional to S_v * W_bar[v, m]
    instant_bonds: List[List[float]] = []
    for v in range(n_val):
        instant_bonds.append([s_norm[v] * clipped[v][m] for m in range(n_miners)])
    # Normalize each miner column so instant bonds sum to 1 across validators
    col_sums = [sum(instant_bonds[v][m] for v in range(n_val)) for m in range(n_miners)]
    for v in range(n_val):
        for m in range(n_miners):
            instant_bonds[v][m] = instant_bonds[v][m] / col_sums[m] if col_sums[m] > 1e-12 else 0.0

    # Liquid alpha EMA bond update
    effective_alphas: List[List[float]] = []
    new_bonds: List[List[float]] = [[0.0 for _ in range(n_miners)] for _ in range(n_val)]
    for v in range(n_val):
        row_a: List[float] = []
        for m in range(n_miners):
            if liquid_alpha_enabled:
                # Faster bond decay when validator diverges from consensus weight C_m
                diff = abs(w_norm[v][m] - consensus[m])
                a = alpha_high if diff > 0.05 else alpha_low
            else:
                a = max(0.01, min(1.0, float(bond_alpha)))
            row_a.append(round(a, 4))
            pb = float(prev_bonds[v][m]) if (prev_bonds is not None and len(prev_bonds) == n_val) else instant_bonds[v][m]
            new_bonds[v][m] = (1.0 - a) * pb + a * instant_bonds[v][m]
        effective_alphas.append(row_a)

    # Validator dividends D_v = normalize(sum_m B_{v,m} * I_m)
    raw_dividends = [sum(new_bonds[v][m] * incentives[m] for m in range(n_miners)) for v in range(n_val)]
    dividends = _normalize_vec(raw_dividends)

    # Standard Bittensor emission split: 41% miners, 41% validators, 18% subnet owner
    miner_pool = 0.41 * float(emission_tao_per_tempo)
    val_pool = 0.41 * float(emission_tao_per_tempo)
    owner_take = 0.18 * float(emission_tao_per_tempo)

    # Measure clipping excess (how much stake-weighted mass was clipped by kappa)
    total_raw_mass = sum(s_norm[v] * sum(w_norm[v]) for v in range(n_val))
    total_clipped_mass = sum(raw_incentive)
    clip_fraction = max(0.0, 1.0 - (total_clipped_mass / max(total_raw_mass, 1e-12)))

    # Gini concentration of miner incentives
    sorted_inc = sorted(incentives)
    n_m = len(sorted_inc)
    gini = (
        sum((2 * (i + 1) - n_m - 1) * x for i, x in enumerate(sorted_inc)) / max(n_m * sum(sorted_inc), 1e-12)
        if n_m > 1
        else 0.0
    )

    return {
        "ok": True,
        "validators": n_val,
        "miners": n_miners,
        "kappa": k,
        "liquid_alpha_enabled": bool(liquid_alpha_enabled),
        "normalized_stakes": [round(x, 6) for x in s_norm],
        "consensus_weights": [round(x, 6) for x in consensus],
        "miner_incentives": [round(x, 6) for x in incentives],
        "validator_dividends": [round(x, 6) for x in dividends],
        "bonds_ema": [[round(x, 6) for x in row] for row in new_bonds],
        "effective_alphas": effective_alphas,
        "emission_split": {
            "miner_tao": [round(x * miner_pool, 6) for x in incentives],
            "validator_tao": [round(x * val_pool, 6) for x in dividends],
            "owner_take_tao": round(owner_take, 6),
        },
        "diagnostics": {
            "clip_fraction": round(clip_fraction, 6),
            "miner_incentive_gini": round(max(0.0, gini), 6),
            "dividend_to_stake_ratio": [
                round(dividends[v] / s_norm[v], 4) if s_norm[v] > 1e-9 else 0.0 for v in range(n_val)
            ],
        },
    }


def detect_weight_copying_and_collusion(
    epoch_weights: Sequence[Sequence[Sequence[float]]],
    stakes: Sequence[float],
    *,
    cosine_alert_threshold: float = 0.985,
    spearman_alert_threshold: float = 0.96,
    mc_trials: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Detect weight-copying validators & sybil cabal rings across T epochs.

    Checks both contemporaneous (lag=0) and commit-delayed (lag=1) copying against
    a Monte-Carlo shuffled null distribution to compute empirical p-values and
    emission distortion in basis points.
    """
    n_epochs = len(epoch_weights)
    if n_epochs < 2:
        raise ValueError("epoch_weights requires at least 2 consecutive epochs")
    n_val = len(stakes)
    n_miners = len(epoch_weights[0][0])

    suspects: List[Dict[str, Any]] = []
    pair_scores: List[Dict[str, Any]] = []
    rng = random.Random(seed)

    for v_follower in range(n_val):
        for v_leader in range(n_val):
            if v_follower == v_leader:
                continue
            lag0_cos: List[float] = []
            lag1_cos: List[float] = []
            lag1_sp: List[float] = []
            for t in range(n_epochs):
                wf_t = _normalize_row(epoch_weights[t][v_follower])
                wl_t = _normalize_row(epoch_weights[t][v_leader])
                lag0_cos.append(_cosine_similarity(wf_t, wl_t))
                if t >= 1:
                    wl_prev = _normalize_row(epoch_weights[t - 1][v_leader])
                    lag1_cos.append(_cosine_similarity(wf_t, wl_prev))
                    lag1_sp.append(_spearman_corr(wf_t, wl_prev))

            mean_lag0 = sum(lag0_cos) / len(lag0_cos)
            mean_lag1_cos = sum(lag1_cos) / len(lag1_cos)
            mean_lag1_sp = sum(lag1_sp) / len(lag1_sp)

            # Determine likely lag-1 copier when similarity to leader's previous epoch exceeds lag-0
            best_metric = max(mean_lag0, mean_lag1_cos)
            is_lag_copier = (mean_lag1_cos >= cosine_alert_threshold) and (mean_lag1_cos >= mean_lag0 - 0.005)
            is_sync_clone = (mean_lag0 >= cosine_alert_threshold) and (mean_lag1_sp >= 0.80)

            entry = {
                "follower_idx": v_follower,
                "leader_idx": v_leader,
                "mean_lag0_cosine": round(mean_lag0, 5),
                "mean_lag1_cosine": round(mean_lag1_cos, 5),
                "mean_lag1_spearman": round(mean_lag1_sp, 5),
                "flag": (
                    "LAG1_WEIGHT_COPIER"
                    if is_lag_copier
                    else ("SYNC_CLONE_CABAL" if is_sync_clone else "CLEAN")
                ),
            }
            if is_lag_copier or (is_sync_clone and v_follower > v_leader) or mean_lag1_sp >= spearman_alert_threshold:
                # Monte-Carlo null test (permute miner columns) for empirical p-value
                ge_count = 0
                base_a = _normalize_row(epoch_weights[-1][v_follower])
                base_b = _normalize_row(epoch_weights[-2][v_leader])
                obs_cos = _cosine_similarity(base_a, base_b)
                for _ in range(max(20, mc_trials)):
                    perm = list(base_b)
                    rng.shuffle(perm)
                    if _cosine_similarity(base_a, perm) >= obs_cos:
                        ge_count += 1
                p_val = (ge_count + 1) / (max(20, mc_trials) + 1)
                entry["mc_p_value"] = round(p_val, 5)
                if entry["flag"] != "CLEAN" and p_val <= 0.05:
                    suspects.append(entry)
            pair_scores.append(entry)

    # Compare baseline Yuma incentives vs excluding flagged copiers to quantify emission distortion
    last_epoch = epoch_weights[-1]
    base_yuma = simulate_yuma_consensus(stakes, last_epoch, liquid_alpha_enabled=False)
    copier_indices = sorted({s["follower_idx"] for s in suspects if s["flag"] == "LAG1_WEIGHT_COPIER"})
    clean_stakes = [stakes[v] for v in range(n_val) if v not in copier_indices]
    clean_weights = [last_epoch[v] for v in range(n_val) if v not in copier_indices]

    if clean_stakes and len(clean_stakes) >= 1 and copier_indices:
        clean_yuma = simulate_yuma_consensus(clean_stakes, clean_weights, liquid_alpha_enabled=False)
        distortion_l1 = sum(
            abs(a - b) for a, b in zip(base_yuma["miner_incentives"], clean_yuma["miner_incentives"])
        )
        distortion_bps = round(distortion_l1 * 5000.0, 2)  # TV distance * 10,000 bps
    else:
        distortion_bps = 0.0

    # Risk score 0..100
    risk_score = min(100.0, round(len(suspects) * 28.0 + distortion_bps * 0.06, 2))
    verdict = (
        "HIGH_COLLUSION_RISK"
        if risk_score >= 55.0
        else ("MODERATE_COPYING_DETECTED" if suspects else "HEALTHY_INDEPENDENT_CONSENSUS")
    )

    return {
        "ok": True,
        "epochs_analyzed": n_epochs,
        "validators": n_val,
        "miners": n_miners,
        "flagged_copiers": copier_indices,
        "suspect_pairs_count": len(suspects),
        "suspect_pairs": suspects,
        "emission_distortion_bps": distortion_bps,
        "collusion_risk_score": risk_score,
        "verdict": verdict,
        "top_correlated_pairs": sorted(
            pair_scores, key=lambda x: max(x["mean_lag0_cosine"], x["mean_lag1_cosine"]), reverse=True
        )[:8],
    }


def make_synthetic_subnet_snapshot(
    subnet_id: int = 8,
    *,
    n_validators: int = 8,
    n_miners: int = 12,
    n_epochs: int = 6,
    inject_copier: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a reproducible Bittensor subnet weight matrix fixture for auditing."""
    rng = random.Random(seed + subnet_id * 17)
    stakes = [round(rng.uniform(5_000.0, 60_000.0), 2) for _ in range(n_validators)]
    stakes[0] = max(stakes) * 1.6  # High-stake leader validator

    # True miner quality vector drifting slowly across epochs
    base_quality = [rng.uniform(0.1, 1.0) for _ in range(n_miners)]
    epoch_weights: List[List[List[float]]] = []
    for t in range(n_epochs):
        cur_q = [max(0.02, q + rng.gauss(0.0, 0.08)) for q in base_quality]
        epoch_mat: List[List[float]] = []
        for v in range(n_validators):
            if inject_copier and v == n_validators - 1 and t >= 1:
                # Delayed lag-1 weight copier replicating validator 0's prior weights + tiny jitter
                copied = [max(0.0, x + rng.gauss(0.0, 0.002)) for x in epoch_weights[t - 1][0]]
                epoch_mat.append(_normalize_row(copied))
            elif inject_copier and v == n_validators - 2:
                # Sybil boost favoring miner 0 and miner 1 slightly above consensus
                row = [max(0.01, q + (0.65 if m in (0, 1) else 0.0) + rng.gauss(0.0, 0.08)) for m, q in enumerate(cur_q)]
                epoch_mat.append(_normalize_row(row))
            else:
                row = [max(0.01, q + rng.gauss(0.0, 0.14)) for q in cur_q]
                epoch_mat.append(_normalize_row(row))
        epoch_weights.append(epoch_mat)

    return {
        "subnet_id": subnet_id,
        "stakes": stakes,
        "epoch_weights": epoch_weights,
        "inject_copier": inject_copier,
    }
