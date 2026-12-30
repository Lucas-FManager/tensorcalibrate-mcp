# TensorCalibrate-MCP

> **2026 Bittensor Global Hackathon — Track 2: Tools & Infrastructure** (Zero TAO / Zero NetUID required · 100% Python stdlib · MIT License)

![TensorCalibrate-MCP Cover](./docs/cover.png)

- **Interactive Studio & Demo Video**: [https://lucas-fmanager.github.io/tensorcalibrate-mcp/](https://lucas-fmanager.github.io/tensorcalibrate-mcp/)
- **ERC-8004 Discovery Card**: [https://lucas-fmanager.github.io/tensorcalibrate-mcp/.well-known/agent-card.json](https://lucas-fmanager.github.io/tensorcalibrate-mcp/.well-known/agent-card.json)
- **Author**: Nguyen Cat Luong ([`Lucas-FManager`](https://github.com/Lucas-FManager) · X: [`@LucasNguyen188`](https://x.com/LucasNguyen188))

## Why Bittensor Needs TensorCalibrate-MCP

Existing open-source subnet dashboards and scanners either display passive metagraph telemetry or run heuristic rule lists without statistical null testing or probability calibration. **TensorCalibrate-MCP** gives subnet owners, validators, and autonomous AI agents a deterministic, zero-dependency MCP toolkit that solves three critical infrastructure gaps:

1. **Exact Yuma Consensus & α-Liquid Bond EMA Simulator (`tensorcalibrate/yuma_simulator.py`)**:
   - Models stake-weighted consensus clipping at $\kappa = 0.5$, clipped weight aggregation $\bar{W}_{v,m} = \min(W_{v,m}, C_m)$, dynamic liquid-alpha bond EMA updates, validator dividends, miner incentives, and Gini emission concentration.
2. **Monte-Carlo Weight-Copying & Sybil Cabal Detector**:
   - Computes both contemporaneous (`lag=0`) and commit-delayed (`lag=1`) Cosine & Spearman rank correlations across epochs, validates anomalies against a **200-trial shuffled null distribution** (empirical $p$-value), and quantifies exact **emission distortion in basis points** by re-running Yuma Consensus with flagged copiers removed.
3. **Out-of-Fold Isotonic PAVA + Projected Simplex Multi-Miner Ensembler (`tensorcalibrate/calibrator.py`)**:
   - Deduplicates near-identical sybil miner clones automatically before fitting non-negative simplex weights across 5 leak-free CV folds, applies monotone Isotonic PAVA calibration, verifies loss reduction with **paired bootstrap 95% CI**, and exposes a **Pareto latency-cost-quality router** across subnets (SN1, SN8, SN18, SN64).
4. **Agent-Native MCP (`2024-11-05`) + Coinbase `x402` USDC Settlement**:
   - Exposes 7 strictly read-only tools over both `stdio` and Streamable HTTP (`/.well-known/agent-card.json` ERC-8004 card + `X-Require-x402: 1` HTTP `402 Payment Required` quotes in Base USDC).

## Quickstart & Reproducible Benchmark

```bash
# Run the reproducible benchmark suite (zero external dependencies)
python3 -m tensorcalibrate.mcp_server --benchmark

# Run the HTTP MCP + x402 + ERC-8004 server
python3 -m tensorcalibrate.mcp_server --transport http --port 18771

# Run full pytest verification suite
pytest -q
```

### Claude Desktop / Cursor / Antigravity MCP Config

```json
{
  "mcpServers": {
    "tensorcalibrate": {
      "command": "python3",
      "args": ["-m", "tensorcalibrate.mcp_server", "--transport", "stdio"]
    }
  }
}
```

## Security & Invariants

- 100% read-only tools (`readOnlyHint: true`), zero private keys, zero wallet custody, zero TAO staking required.
- Pure Python 3.9+ standard library core (`0` supply-chain vulnerabilities).
