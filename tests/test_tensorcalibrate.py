"""Unit & invariant pytest suite for TensorCalibrate-MCP (22 tests)."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tensorcalibrate import __version__
from tensorcalibrate.calibrator import (
    apply_isotonic_pava,
    brier_score,
    calibrate_multi_miner_ensemble,
    expected_calibration_error,
    fit_isotonic_pava,
    make_synthetic_calibration_dataset,
    paired_bootstrap_ci,
    project_to_simplex,
    route_pareto_miners,
)
from tensorcalibrate.mcp_server import (
    _make_handler,
    build_agent_card,
    build_tool_specs,
    build_x402_quote,
    call_tool,
    dispatch_jsonrpc,
    run_full_benchmark,
)
from tensorcalibrate.yuma_simulator import (
    detect_weight_copying_and_collusion,
    make_synthetic_subnet_snapshot,
    simulate_yuma_consensus,
)


def test_version():
    assert __version__ == "1.0.0"


def test_yuma_consensus_normalizes_and_splits_emission():
    snap = make_synthetic_subnet_snapshot(subnet_id=8)
    out = simulate_yuma_consensus(snap["stakes"], snap["epoch_weights"][-1], kappa=0.5, emission_tao_per_tempo=10.0)
    assert out["ok"] is True
    assert abs(sum(out["miner_incentives"]) - 1.0) < 1e-4
    assert abs(sum(out["validator_dividends"]) - 1.0) < 1e-4
    assert abs(sum(out["emission_split"]["miner_tao"]) - 4.1) < 1e-3
    assert abs(sum(out["emission_split"]["validator_tao"]) - 4.1) < 1e-3
    assert out["emission_split"]["owner_take_tao"] == 1.8


def test_yuma_consensus_kappa_bounds_and_liquid_alpha():
    snap = make_synthetic_subnet_snapshot(subnet_id=18)
    r_liq = simulate_yuma_consensus(snap["stakes"], snap["epoch_weights"][-1], kappa=0.99, liquid_alpha_enabled=True)
    r_fix = simulate_yuma_consensus(snap["stakes"], snap["epoch_weights"][-1], kappa=0.01, liquid_alpha_enabled=False, bond_alpha=0.2)
    assert r_liq["kappa"] == 0.95
    assert r_fix["kappa"] == 0.05
    assert all(a == 0.2 for row in r_fix["effective_alphas"] for a in row)


def test_yuma_consensus_validation_errors():
    with pytest.raises(ValueError):
        simulate_yuma_consensus([], [])
    with pytest.raises(ValueError):
        simulate_yuma_consensus([1.0, 2.0], [[0.5, 0.5]])
    with pytest.raises(ValueError):
        simulate_yuma_consensus([1.0], [[0.5], [0.5]])


def test_yuma_bond_ema_uses_prev_bonds():
    stakes = [100.0, 100.0]
    weights = [[0.8, 0.2], [0.8, 0.2]]
    prev = [[0.1, 0.9], [0.9, 0.1]]
    out = simulate_yuma_consensus(stakes, weights, liquid_alpha_enabled=False, bond_alpha=0.5, prev_bonds=prev)
    assert out["bonds_ema"][0][0] != prev[0][0]
    assert 0.0 <= out["bonds_ema"][0][0] <= 1.0


def test_weight_copying_detects_injected_lag1_copier():
    snap = make_synthetic_subnet_snapshot(subnet_id=8, inject_copier=True, seed=77)
    res = detect_weight_copying_and_collusion(snap["epoch_weights"], snap["stakes"])
    assert res["ok"] is True
    assert (len(snap["stakes"]) - 1) in res["flagged_copiers"]
    assert res["suspect_pairs_count"] >= 1
    assert res["collusion_risk_score"] > 0.0
    assert res["verdict"] in ("MODERATE_COPYING_DETECTED", "HIGH_COLLUSION_RISK")


def test_weight_copying_clean_subnet_has_low_risk():
    snap = make_synthetic_subnet_snapshot(subnet_id=1, inject_copier=False, seed=123)
    res = detect_weight_copying_and_collusion(snap["epoch_weights"], snap["stakes"])
    assert res["ok"] is True
    assert res["collusion_risk_score"] <= 35.0


def test_weight_copying_requires_two_epochs():
    with pytest.raises(ValueError):
        detect_weight_copying_and_collusion([[[0.5, 0.5]]], [10.0])


def test_isotonic_pava_monotone_and_bounded():
    probs = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
    labels = [0, 1, 0, 0, 1, 0, 1]
    knots = fit_isotonic_pava(probs, labels)
    ys = [y for _, y in knots]
    assert all(ys[i] <= ys[i + 1] + 1e-12 for i in range(len(ys) - 1))
    preds = apply_isotonic_pava(knots, probs)
    assert all(0.0 < p < 1.0 for p in preds)


def test_project_to_simplex_invariant():
    w = project_to_simplex([2.5, -1.0, 0.3, 0.8])
    assert abs(sum(w) - 1.0) < 1e-9
    assert all(x >= 0.0 for x in w)


def test_calibration_cuts_brier_and_drops_sybil_clone():
    ds = make_synthetic_calibration_dataset(n_samples=400, seed=2026)
    res = calibrate_multi_miner_ensemble(ds["miner_probs"], ds["labels"], miner_names=ds["miner_names"])
    assert res["ok"] is True
    assert any(d["dropped"] == "miner_sybil_clone" for d in res["dropped_sybils"])
    assert res["learned_simplex_weights"]["miner_sybil_clone"] == 0.0
    assert res["metrics"]["brier_delta"] > 0.0
    assert res["metrics"]["ece_reduction_pct"] > 35.0
    assert res["paired_bootstrap_ci95"]["win_prob"] >= 0.95


def test_brier_and_ece_exact_zero():
    assert brier_score([1.0, 0.0, 1.0], [1, 0, 1]) == 0.0
    assert expected_calibration_error([1.0, 0.0], [1, 0]) == 0.0


def test_paired_bootstrap_ci_positive():
    b = [0.25] * 40
    u = [0.10] * 40
    ci = paired_bootstrap_ci(b, u, n_boot=100)
    assert abs(ci["mean_improvement"] - 0.15) < 1e-6
    assert ci["win_prob"] == 1.0


def test_pareto_router_respects_sla_constraints():
    res = route_pareto_miners(max_latency_ms=300.0, max_cost_usd_1k=0.10, top_k=3)
    assert res["ok"] is True
    assert res["feasible_count"] >= 1
    for m in res["selected_miners"]:
        assert m["latency_ms"] <= 300.0
        assert m["cost_usd_1k"] <= 0.10


def test_x402_quote_base_and_sepolia():
    qb = build_x402_quote("bt_audit_subnet_health", "base")
    qs = build_x402_quote("bt_generate_x402_quote", "base-sepolia")
    assert qb["payment_requirements"]["asset"] == "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
    assert qs["payment_requirements"]["network"] == "base-sepolia"
    assert qs["price_usdc"] == "0"


def test_all_seven_mcp_tools_readonly_and_callable():
    specs = build_tool_specs()
    assert len(specs) == 7
    for s in specs:
        assert s["annotations"]["readOnlyHint"] is True
        out = call_tool(s["name"], {})
        assert out["ok"] is True


def test_jsonrpc_lifecycle_and_error_handling():
    init = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "tensorcalibrate-mcp"
    lst = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(lst["result"]["tools"]) == 7
    call = dispatch_jsonrpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "bt_run_full_benchmark", "arguments": {}}}
    )
    assert call["result"]["isError"] is False
    bad = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}})
    assert bad["result"]["isError"] is True
    assert dispatch_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    unknown_m = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 5, "method": "foo/bar"})
    assert unknown_m["error"]["code"] == -32601


def test_agent_card_invariants():
    card = build_agent_card()
    assert card["type"] == "https://eips.ethereum.org/EIPS/eip-8004#registration-v1"
    assert card["safety"]["zeroPrivateKeys"] is True
    assert card["safety"]["zeroTaoRequired"] is True
    assert len(card["capabilities"]) == 7


def test_http_server_health_card_and_x402_402():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/.well-known/agent-card.json", timeout=3) as r:
            assert r.status == 200
            assert json.loads(r.read().decode())["name"] == "TensorCalibrate-MCP"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "bt_audit_subnet_health"}}).encode(),
            headers={"Content-Type": "application/json", "X-Require-x402": "1"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=3)
        assert exc.value.code == 402
        assert exc.value.headers.get("X-PAYMENT-REQUIRED")
    finally:
        srv.shutdown()
        srv.server_close()


def test_full_benchmark_receipt():
    bm = run_full_benchmark(subnet_id=8)
    assert bm["ok"] is True
    assert bm["pava_calibration"]["brier_delta"] > 0.0
    assert len(bm["pareto_selected_top3"]) == 3
