"""TensorCalibrate-MCP Server (`stdio` + `HTTP` JSON-RPC 2.0) with Coinbase x402 USDC
micropayment quotes and ERC-8004 `/.well-known/agent-card.json` discovery.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tensorcalibrate import __version__
from tensorcalibrate.calibrator import (
    calibrate_multi_miner_ensemble,
    make_synthetic_calibration_dataset,
    route_pareto_miners,
)
from tensorcalibrate.yuma_simulator import (
    detect_weight_copying_and_collusion,
    make_synthetic_subnet_snapshot,
    simulate_yuma_consensus,
)

PAY_TO_BASE = "0xD3Cd6EEEf8E829AF4683DF258593e8900c5758bE"
USDC_BASE_MAINNET = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
ERC8021_BUILDER_CODE = "quant_ai_mcp"

TOOL_PRICES_ATOMIC: Dict[str, int] = {
    "bt_simulate_yuma_consensus": 5_000,
    "bt_detect_weight_copying": 10_000,
    "bt_calibrate_miner_ensemble": 10_000,
    "bt_route_pareto_miners": 5_000,
    "bt_audit_subnet_health": 10_000,
    "bt_generate_x402_quote": 0,
    "bt_run_full_benchmark": 8_000,
}


def build_x402_quote(tool_name: str, network: str = "base") -> Dict[str, Any]:
    amount = TOOL_PRICES_ATOMIC.get(tool_name, 5_000)
    is_sepolia = str(network).lower() == "base-sepolia"
    asset = (
        "0x036CbD53842c5426634e7929541eC2318f3dCF7e"
        if is_sepolia
        else USDC_BASE_MAINNET
    )
    req_obj = {
        "x402Version": 1,
        "scheme": "exact",
        "network": "base-sepolia" if is_sepolia else "base",
        "maxAmountRequired": str(amount),
        "asset": asset,
        "payTo": PAY_TO_BASE,
        "resource": f"https://lucas-fmanager.github.io/tensorcalibrate-mcp/mcp#{tool_name}",
        "description": f"TensorCalibrate-MCP read-only tool: {tool_name}",
        "builderCode": ERC8021_BUILDER_CODE,
    }
    header_b64 = base64.b64encode(json.dumps(req_obj).encode("utf-8")).decode("ascii")
    return {
        "ok": True,
        "tool": tool_name,
        "price_usdc": f"{amount / 1_000_000:.6f}".rstrip("0").rstrip(".") or "0",
        "payment_requirements": req_obj,
        "x_payment_required_header_b64": header_b64,
    }


def run_full_benchmark(subnet_id: int = 8) -> Dict[str, Any]:
    snap = make_synthetic_subnet_snapshot(subnet_id=subnet_id, inject_copier=True)
    yuma = simulate_yuma_consensus(snap["stakes"], snap["epoch_weights"][-1])
    collusion = detect_weight_copying_and_collusion(snap["epoch_weights"], snap["stakes"])
    cal_ds = make_synthetic_calibration_dataset()
    cal = calibrate_multi_miner_ensemble(
        cal_ds["miner_probs"], cal_ds["labels"], miner_names=cal_ds["miner_names"]
    )
    pareto = route_pareto_miners()
    return {
        "ok": True,
        "version": __version__,
        "subnet_id": subnet_id,
        "yuma_summary": {
            "clip_fraction": yuma["diagnostics"]["clip_fraction"],
            "miner_incentive_gini": yuma["diagnostics"]["miner_incentive_gini"],
        },
        "collusion_audit": {
            "verdict": collusion["verdict"],
            "flagged_copiers": collusion["flagged_copiers"],
            "emission_distortion_bps": collusion["emission_distortion_bps"],
            "collusion_risk_score": collusion["collusion_risk_score"],
        },
        "pava_calibration": cal["metrics"],
        "paired_bootstrap_ci95": cal["paired_bootstrap_ci95"],
        "dropped_sybils": cal["dropped_sybils"],
        "pareto_selected_top3": [m["name"] for m in pareto["selected_miners"]],
    }


def _audit_subnet_health(args: Dict[str, Any]) -> Dict[str, Any]:
    subnet_id = int(args.get("subnet_id") or 8)
    inject_copier = bool(args.get("inject_copier", True))
    snap = make_synthetic_subnet_snapshot(subnet_id=subnet_id, inject_copier=inject_copier)
    stakes = args.get("stakes") or snap["stakes"]
    epoch_weights = args.get("epoch_weights") or snap["epoch_weights"]
    yuma = simulate_yuma_consensus(stakes, epoch_weights[-1])
    collusion = detect_weight_copying_and_collusion(epoch_weights, stakes)
    health_score = round(max(0.0, 100.0 - collusion["collusion_risk_score"] * 0.65 - yuma["diagnostics"]["clip_fraction"] * 25.0), 2)
    return {
        "ok": True,
        "subnet_id": subnet_id,
        "health_score": health_score,
        "verdict": collusion["verdict"],
        "flagged_copiers": collusion["flagged_copiers"],
        "emission_distortion_bps": collusion["emission_distortion_bps"],
        "clip_fraction": yuma["diagnostics"]["clip_fraction"],
        "miner_incentive_gini": yuma["diagnostics"]["miner_incentive_gini"],
    }


def build_tool_specs() -> List[Dict[str, Any]]:
    return [
        {
            "name": "bt_simulate_yuma_consensus",
            "description": "Simulate stake-weighted Bittensor Yuma Consensus (kappa=0.5 clipping, liquid alpha bond EMA, dividends & incentives).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stakes": {"type": "array", "items": {"type": "number"}},
                    "weights": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "kappa": {"type": "number", "default": 0.5},
                    "liquid_alpha_enabled": {"type": "boolean", "default": True},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_detect_weight_copying",
            "description": "Detect lag-1 weight-copying validators & sybil cabals with Monte-Carlo empirical p-values and emission distortion bps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stakes": {"type": "array", "items": {"type": "number"}},
                    "epoch_weights": {"type": "array"},
                    "subnet_id": {"type": "integer", "default": 8},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_calibrate_miner_ensemble",
            "description": "Leak-free K-fold OOF Isotonic PAVA + projected simplex multi-miner ensembler with sybil deduplication & paired bootstrap 95% CI.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "miner_probs": {"type": "array"},
                    "labels": {"type": "array", "items": {"type": "integer"}},
                    "miner_names": {"type": "array", "items": {"type": "string"}},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_route_pareto_miners",
            "description": "Select Pareto-optimal miners across Bittensor subnets (SN1/SN8/SN18/SN64) under latency & cost SLA caps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidates": {"type": "array"},
                    "max_latency_ms": {"type": "number", "default": 350.0},
                    "max_cost_usd_1k": {"type": "number", "default": 0.15},
                    "top_k": {"type": "integer", "default": 3},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_audit_subnet_health",
            "description": "Combined Yuma Consensus & Weight-Copying health audit returning a 0..100 subnet integrity score.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subnet_id": {"type": "integer", "default": 8},
                    "inject_copier": {"type": "boolean", "default": True},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_generate_x402_quote",
            "description": "Generate Coinbase x402 v1 USDC micropayment requirements (Base / Base Sepolia) for any TensorCalibrate-MCP tool.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "default": "bt_audit_subnet_health"},
                    "network": {"type": "string", "default": "base"},
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bt_run_full_benchmark",
            "description": "Execute full reproducible benchmark across Yuma Consensus, collusion detection, OOF PAVA calibration, and Pareto routing.",
            "inputSchema": {
                "type": "object",
                "properties": {"subnet_id": {"type": "integer", "default": 8}},
            },
            "annotations": {"readOnlyHint": True},
        },
    ]


def build_agent_card() -> Dict[str, Any]:
    return {
        "type": "https://eips.ethereum.org/EIPS/eip-8004#registration-v1",
        "schemaVersion": "1.0.0",
        "name": "TensorCalibrate-MCP",
        "handle": "tensorcalibrate-mcp",
        "version": __version__,
        "description": (
            "Bittensor Developer Tooling & Calibration Suite: Yuma Consensus kappa=0.5 simulator, "
            "Monte-Carlo weight-copying collusion auditor, OOF Isotonic PAVA multi-miner ensembler, "
            "and x402 USDC-enabled MCP server (0 TAO / 0 NetUID required)."
        ),
        "repository": "https://github.com/Lucas-FManager/tensorcalibrate-mcp",
        "liveDemo": "https://lucas-fmanager.github.io/tensorcalibrate-mcp/",
        "capabilities": [t["name"] for t in build_tool_specs()],
        "paymentAddresses": {"base": PAY_TO_BASE, "solana": "AQ5RKHgNyzpet64NZwCkywQ7Ai4EteYHF8PnWdr9Mdv9"},
        "builderCode": ERC8021_BUILDER_CODE,
        "safety": {"readOnly": True, "zeroPrivateKeys": True, "zeroTaoRequired": True},
    }


def call_tool(name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    a = dict(args or {})
    if name == "bt_simulate_yuma_consensus":
        snap = make_synthetic_subnet_snapshot()
        return simulate_yuma_consensus(
            a.get("stakes") or snap["stakes"],
            a.get("weights") or snap["epoch_weights"][-1],
            kappa=float(a.get("kappa", 0.5)),
            liquid_alpha_enabled=bool(a.get("liquid_alpha_enabled", True)),
        )
    if name == "bt_detect_weight_copying":
        snap = make_synthetic_subnet_snapshot(subnet_id=int(a.get("subnet_id", 8)))
        return detect_weight_copying_and_collusion(
            a.get("epoch_weights") or snap["epoch_weights"],
            a.get("stakes") or snap["stakes"],
        )
    if name == "bt_calibrate_miner_ensemble":
        ds = make_synthetic_calibration_dataset()
        return calibrate_multi_miner_ensemble(
            a.get("miner_probs") or ds["miner_probs"],
            a.get("labels") or ds["labels"],
            miner_names=a.get("miner_names") or ds["miner_names"],
        )
    if name == "bt_route_pareto_miners":
        return route_pareto_miners(
            candidates=a.get("candidates"),
            max_latency_ms=float(a.get("max_latency_ms", 350.0)),
            max_cost_usd_1k=float(a.get("max_cost_usd_1k", 0.15)),
            top_k=int(a.get("top_k", 3)),
        )
    if name == "bt_audit_subnet_health":
        return _audit_subnet_health(a)
    if name == "bt_generate_x402_quote":
        return build_x402_quote(str(a.get("tool_name") or "bt_audit_subnet_health"), str(a.get("network") or "base"))
    if name == "bt_run_full_benchmark":
        return run_full_benchmark(subnet_id=int(a.get("subnet_id", 8)))
    raise KeyError(f"Unknown tool: {name}")


def dispatch_jsonrpc(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = req.get("id")
    method = str(req.get("method") or "")
    params = req.get("params") or {}
    if req_id is None and method.startswith("notifications/"):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "tensorcalibrate-mcp", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": build_tool_specs()}}
    if method == "tools/call":
        try:
            out = call_tool(str(params.get("name") or ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": False, "content": [{"type": "text", "text": json.dumps(out)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any, extra_headers: Optional[Dict[str, str]] = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/mcp/health", "/health"):
                self._send_json(200, {"status": "ok", "version": __version__, "tools_count": len(build_tool_specs())})
            elif self.path == "/.well-known/agent-card.json":
                self._send_json(200, build_agent_card())
            elif self.path == "/mcp/x402/pricing":
                self._send_json(200, {"x402Version": 1, "payTo": PAY_TO_BASE, "tools": TOOL_PRICES_ATOMIC})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n).decode("utf-8")
            req = json.loads(raw) if raw.strip() else {}
            if self.headers.get("X-Require-x402") == "1" and req.get("method") == "tools/call":
                tname = str((req.get("params") or {}).get("name") or "")
                q = build_x402_quote(tname)
                self._send_json(
                    HTTPStatus.PAYMENT_REQUIRED,
                    {"x402Version": 1, "accepts": [q["payment_requirements"]]},
                    extra_headers={"X-PAYMENT-REQUIRED": q["x_payment_required_header_b64"]},
                )
                return
            resp = dispatch_jsonrpc(req)
            self._send_json(200, resp if resp is not None else {"ok": True})

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TensorCalibrate-MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18771)
    parser.add_argument("--list-tools", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args(argv)

    if args.list_tools:
        print(json.dumps(build_tool_specs(), ensure_ascii=False, indent=2))
        return 0
    if args.benchmark:
        print(json.dumps(run_full_benchmark(), ensure_ascii=False, indent=2))
        return 0
    if args.transport == "http":
        srv = ThreadingHTTPServer((args.host, args.port), _make_handler())
        print(f"[tensorcalibrate-mcp] listening on http://{args.host}:{args.port}", flush=True)
        srv.serve_forever()
        return 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = dispatch_jsonrpc(json.loads(line))
        if resp is not None:
            print(json.dumps(resp), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
