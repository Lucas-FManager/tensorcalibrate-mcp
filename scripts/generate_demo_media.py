#!/usr/bin/env python3
"""Zero-dependency SVG -> PNG (macOS qlmanage/sips) -> 45s H.264 MP4 (ffmpeg) generator for TensorCalibrate-MCP."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT))

from tensorcalibrate.mcp_server import run_full_benchmark


def _svg_to_png(svg_text: str, out_png: Path, tmp_dir: Path, name: str) -> None:
    svg_path = tmp_dir / f"{name}.svg"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["/usr/bin/qlmanage", "-t", "-s", "1280", "-o", str(tmp_dir), str(svg_path)],
        check=True,
        capture_output=True,
    )
    rendered = tmp_dir / f"{name}.svg.png"
    subprocess.run(
        ["/usr/bin/sips", "-z", "720", "1280", str(rendered), "--out", str(out_png)],
        check=True,
        capture_output=True,
    )


def _header(tag: str, title: str, subtitle: str) -> str:
    return f"""
  <rect width="1280" height="720" fill="#060a14"/>
  <g stroke="#0f182c" stroke-width="1">
    {''.join(f'<line x1="{x}" y1="0" x2="{x}" y2="720"/>' for x in range(0, 1280, 64))}
    {''.join(f'<line x1="0" y1="{y}" x2="1280" y2="{y}"/>' for y in range(0, 720, 64))}
  </g>
  <rect x="0" y="0" width="1280" height="6" fill="#06b6d4"/>
  <rect x="0" y="0" width="420" height="6" fill="#10b981"/>
  <rect x="56" y="42" width="360" height="36" rx="18" fill="#0e283a" stroke="#06b6d4" stroke-width="2"/>
  <text x="76" y="66" fill="#38bdf8" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="bold">{html.escape(tag)}</text>
  <text x="56" y="136" fill="#f8fafc" font-family="Helvetica,Arial,sans-serif" font-size="44" font-weight="bold">{html.escape(title)}</text>
  <text x="56" y="176" fill="#94a3b8" font-family="Helvetica,Arial,sans-serif" font-size="21">{html.escape(subtitle)}</text>
  <text x="56" y="688" fill="#64748b" font-family="Helvetica,Arial,sans-serif" font-size="15">TensorCalibrate-MCP · 2026 Bittensor Global Hackathon (Track 2: Tools &amp; Infrastructure) · github.com/Lucas-FManager/tensorcalibrate-mcp</text>
"""


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    tmp = DOCS / "_frames"
    tmp.mkdir(exist_ok=True)
    bm = run_full_benchmark(subnet_id=8)

    # Slide 1: Cover
    cards = [
        ("YUMA CLIPPING + EMA", f"kappa=0.5 · Gini {bm['yuma_summary']['miner_incentive_gini']:.3f}", "Exact stake-weighted consensus", "#10b981"),
        ("COLLUSION AUDITOR", f"{bm['collusion_audit']['emission_distortion_bps']:.1f} bps distortion", f"Risk {bm['collusion_audit']['collusion_risk_score']:.1f}/100 · Lag-1 copier caught", "#f59e0b"),
        ("ADAPTIVE PLATT + PAVA", f"ECE -{bm['pava_calibration']['ece_reduction_pct']:.1f}%", f"Brier Δ +{bm['pava_calibration']['brier_delta']:.4f} · Win {bm['paired_bootstrap_ci95']['win_prob']*100:.0f}%", "#38bdf8"),
        ("MCP + COINBASE x402", "7 Read-Only Tools", "ERC-8004 card · Base USDC 0.005", "#a78bfa"),
    ]
    cards_svg = []
    for i, (k, v, sub, col) in enumerate(cards):
        x0 = 56 + (i % 2) * 596
        y0 = 224 + (i // 2) * 198
        cards_svg.append(
            f'<rect x="{x0}" y="{y0}" width="572" height="172" rx="16" fill="#0d1526" stroke="{col}" stroke-width="2"/>'
            f'<text x="{x0+28}" y="{y0+42}" fill="{col}" font-family="Helvetica,Arial,sans-serif" font-size="18" font-weight="bold">{html.escape(k)}</text>'
            f'<text x="{x0+28}" y="{y0+96}" fill="#f8fafc" font-family="Helvetica,Arial,sans-serif" font-size="36" font-weight="bold">{html.escape(v)}</text>'
            f'<text x="{x0+28}" y="{y0+140}" fill="#94a3b8" font-family="Helvetica,Arial,sans-serif" font-size="18">{html.escape(sub)}</text>'
        )
    s1 = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">{_header("BITTENSOR TRACK 2 · $0 TAO", "TensorCalibrate-MCP", "Yuma Consensus Collusion Auditor · Platt+PAVA Calibrator · x402 MCP Server")}{"".join(cards_svg)}</svg>'

    # Slide 2: Forensics
    lines2 = [
        f"Subnet Audited: SN8  |  Verdict: {bm['collusion_audit']['verdict']}",
        f"Flagged Lag-1 Copiers: validator index {bm['collusion_audit']['flagged_copiers']}",
        f"Emission Distortion Measured: {bm['collusion_audit']['emission_distortion_bps']:.2f} bps",
        f"Collusion Risk Score: {bm['collusion_audit']['collusion_risk_score']:.2f} / 100.0",
        "Signals: Lag-0 vs Lag-1 Cosine + Spearman Rank Corr + 200-trial Permutation p-value",
        "Impact: Protects honest validators & subnet alpha emissions from weight copying.",
    ]
    l2_svg = "".join(
        f'<text x="92" y="{288 + i*54}" fill="{"#fbbf24" if i==0 else "#e2e8f0"}" font-family="Helvetica,Arial,sans-serif" font-size="23" font-weight="{"bold" if i in (0,2) else "normal"}">›  {html.escape(ln)}</text>'
        for i, ln in enumerate(lines2)
    )
    s2 = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">{_header("MODULE 1 · YUMA FORENSICS", "Catching Lag-1 Weight Copiers", "Monte-Carlo shuffled null test detects commit-delayed copying & emission theft")}<rect x="56" y="220" width="1168" height="404" rx="16" fill="#0d1526" stroke="#1e2f4f" stroke-width="2"/>{l2_svg}</svg>'

    # Slide 3: Calibration + Pareto
    clines = [
        f"Baseline Brier:    {bm['pava_calibration']['baseline_brier']:.6f}",
        f"Calibrated Brier:  {bm['pava_calibration']['calibrated_oof_brier']:.6f}",
        f"Loss Reduction:   +{bm['pava_calibration']['brier_delta']:.6f}",
        f"ECE Reduction:    -{bm['pava_calibration']['ece_reduction_pct']:.2f}%",
        f"Bootstrap Win %:   {bm['paired_bootstrap_ci95']['win_prob']*100:.1f}%",
        f"Sybil Dropped:     {len(bm['dropped_sybils'])} clone(s)",
    ]
    cl_svg = "".join(f'<text x="88" y="{318+i*48}" fill="#f1f5f9" font-family="Menlo,monospace" font-size="21">{html.escape(ln)}</text>' for i, ln in enumerate(clines))
    p_svg = "".join(
        f'<rect x="690" y="{312+i*88}" width="500" height="68" rx="10" fill="#132038" stroke="#06b6d4" stroke-width="1.5"/>'
        f'<text x="716" y="{354+i*88}" fill="#f8fafc" font-family="Helvetica,Arial,sans-serif" font-size="23" font-weight="bold">#{i+1}  {html.escape(name)}  (Pareto-Optimal)</text>'
        for i, name in enumerate(bm["pareto_selected_top3"])
    )
    s3 = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">'
        f'{_header("MODULE 2 · OOF CALIBRATION", "Sybil Deduplication & Platt+PAVA", "5-fold leak-free simplex ensemble beats equal-weight averaging with 95% CI")}'
        f'<rect x="56" y="220" width="562" height="404" rx="16" fill="#0d1526" stroke="#10b981" stroke-width="2"/>'
        f'<text x="88" y="264" fill="#34d399" font-family="Helvetica,Arial,sans-serif" font-size="20" font-weight="bold">CALIBRATION METRICS</text>{cl_svg}'
        f'<rect x="658" y="220" width="566" height="404" rx="16" fill="#0d1526" stroke="#38bdf8" stroke-width="2"/>'
        f'<text x="690" y="264" fill="#38bdf8" font-family="Helvetica,Arial,sans-serif" font-size="20" font-weight="bold">PARETO TOP-3 SUBNET ROUTER</text>{p_svg}</svg>'
    )

    # Slide 4: MCP + x402
    code_lines = [
        "$ python3 -m tensorcalibrate.mcp_server --benchmark",
        "  ✓ Yuma Consensus kappa=0.5 + liquid-alpha EMA",
        "  ✓ Lag-1 weight copier detected + Monte-Carlo p-value",
        "  ✓ OOF Platt+PAVA + sybil dedup + Pareto miner router",
        "",
        "$ python3 -m tensorcalibrate.mcp_server --transport http --port 18771",
        "  ✓ GET /.well-known/agent-card.json  (ERC-8004 Discovery)",
        "  ✓ POST /mcp + X-Require-x402: 1     (HTTP 402 USDC on Base)",
    ]
    c_svg = "".join(
        f'<text x="92" y="{284+i*42}" fill="{"#38bdf8" if ln.startswith("$") else "#e2e8f0"}" font-family="Menlo,monospace" font-size="20" font-weight="{"bold" if ln.startswith("$") else "normal"}">{html.escape(ln)}</text>'
        for i, ln in enumerate(code_lines)
    )
    s4 = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">{_header("MODULE 3 · AGENT-NATIVE MCP", "7 Read-Only Tools · x402 Ready", "Zero-dependency Python 3.9+ stdlib · Plug into Claude, Cursor & Antigravity")}<rect x="56" y="220" width="1168" height="404" rx="16" fill="#0d1526" stroke="#8b5cf6" stroke-width="2"/>{c_svg}</svg>'

    for i, svg in enumerate((s1, s2, s3, s4)):
        _svg_to_png(svg, tmp / f"slide_{i}.png", tmp, f"s{i}")
    (DOCS / "cover.png").write_bytes((tmp / "slide_0.png").read_bytes())

    list_txt = tmp / "concat.txt"
    entries = [f"file '{tmp / f'slide_{i}.png'}'\nduration 11.25" for i in range(4)]
    entries.append(f"file '{tmp / 'slide_3.png'}'")
    list_txt.write_text("\n".join(entries) + "\n", encoding="utf-8")

    out_mp4 = DOCS / "tensorcalibrate_demo.mp4"
    subprocess.run(
        [
            "/usr/local/bin/ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt),
            "-vf", "scale=1280:720,format=yuv420p", "-r", "24", "-t", "45",
            "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    for p in tmp.glob("*"):
        p.unlink()
    tmp.rmdir()
    print(json.dumps({"ok": True, "cover": str(DOCS / "cover.png"), "video": str(out_mp4), "size_bytes": out_mp4.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
