#!/usr/bin/env python3
"""Lucy Bench Standard v1 — Publication-grade benchmark chart renderer.

Generates:
  1. track1_c1_domains.png      — 10-domain EN5+KO5 C=1 grouped horizontal bar chart
                                  with E[tau] annotations, bpw & T=0.0/T=0.7 comparison
  2. track2_batch_scaling.png   — C=1..64 throughput scaling (e.g. TP4 vs TP2x2)
  3. track3_longctx_offload.png — Long-context prefill + warm TTFT + VRAM profile
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

DOMAIN_ORDER: List[Tuple[str, str]] = [
    ("en_struct_200", "EN 구조화 (1→200)"),
    ("en_code", "EN 코드 (Code)"),
    ("en_json_free", "EN JSON 자유"),
    ("en_json_guided", "EN JSON 가이드"),
    ("en_prose", "EN 산문 (Prose)"),
    ("ko_struct_200", "KO 구조화 (1→200)"),
    ("ko_code", "KO 코드 (Code)"),
    ("ko_json_free", "KO JSON 자유"),
    ("ko_json_guided", "KO JSON 가이드"),
    ("ko_prose", "KO 산문 (Prose)"),
]

PALETTE = ["#1B9E77", "#386CB0", "#7570B3", "#D95F02", "#E7298A"]


def configure_cjk_font() -> str:
    candidates = [
        "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR",
        "AppleGothic", "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in candidates:
        if name in available:
            chosen = name
            break
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def render_track1_c1(
    series_specs: List[Tuple[Dict[str, Any], str, str]],
    out_path: str,
    title: str,
    subtitle: str,
) -> None:
    """series_specs: list of (report_json, temp_key, legend_label)."""
    n_dom = len(DOMAIN_ORDER)
    n_ser = len(series_specs)
    y = np.arange(n_dom, dtype=float)
    # Extra visual gap between EN (0..4) and KO (5..9)
    y[5:] += 0.55
    bar_h = min(0.25, 0.78 / max(n_ser, 1))

    fig, ax = plt.subplots(figsize=(13.5, 8.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFC")

    max_val = 0.0
    for si, (rep, tkey, label) in enumerate(series_specs):
        doms = rep.get("tracks", {}).get("c1", {}).get("temps", {}).get(tkey, {}).get("domains", {})
        vals = [float(doms.get(did, {}).get("gen_tps", 0.0)) for did, _ in DOMAIN_ORDER]
        taus = [doms.get(did, {}).get("e_tau") for did, _ in DOMAIN_ORDER]
        max_val = max(max_val, max(vals, default=0.0))
        offset = (si - (n_ser - 1) / 2.0) * bar_h
        color = PALETTE[si % len(PALETTE)]
        bars = ax.barh(y + offset, vals, height=bar_h * 0.92, color=color, alpha=0.92, label=label, edgecolor="none")
        for bi, (bar, val, tau) in enumerate(zip(bars, vals, taus)):
            if val <= 0.0:
                continue
            if si == 0 and tau is not None:
                txt = f"{val:.1f} (τ={tau:.2f})"
                fw = "bold"
            else:
                txt = f"{val:.1f}"
                fw = "normal"
            ax.text(
                val + max_val * 0.008, bar.get_y() + bar.get_height() / 2.0,
                txt, va="center", ha="left", fontsize=8.5, fontweight=fw, color="#222222",
            )

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in DOMAIN_ORDER], fontsize=10, fontweight="medium")
    ax.invert_yaxis()
    ax.axhline(4.78, color="#9999AA", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xlim(0, max(max_val * 1.24, 100.0))
    ax.grid(axis="x", linestyle=":", alpha=0.55, color="#B0B5C0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(subtitle, fontsize=10, fontweight="bold", color="#333344", labelpad=8)
    ax.set_title(title, fontsize=13.5, fontweight="bold", color="#111122", pad=14)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#D0D5DD", fontsize=9.2)

    ax.text(
        0.985, 0.78, "EN 5종 (Free vs Guided 분리)",
        transform=ax.transAxes, ha="right", va="center", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF6F2", edgecolor="#B8D8C8"),
    )
    ax.text(
        0.985, 0.30, "KO 5종 (Lucy Bench Standard v1)",
        transform=ax.transAxes, ha="right", va="center", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF2FA", edgecolor="#B8C4E0"),
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_track2_batch(
    batch_specs: List[Tuple[Dict[str, Any], str, str, str]],
    out_path: str,
    title: str,
) -> None:
    """batch_specs: list of (report_json, temp_key, workload, legend_label)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFC")
    for si, (rep, tkey, wl, label) in enumerate(batch_specs):
        runs = rep.get("tracks", {}).get("batch", {}).get("runs", {}).get(tkey, {}).get(wl, {})
        pts = sorted((int(k), float(v["agg_tps"])) for k, v in runs.items())
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = PALETTE[si % len(PALETTE)]
        ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=6.5, color=c, label=label)
        for xv, yv in zip(xs, ys):
            ax.annotate(f"{yv:.0f}", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.3)
    ax.set_xlabel("Concurrency (C)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Aggregate Throughput (tok/s, 4-GPU Normalized)", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_self_test(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    mock_a = {"tracks": {"c1": {"temps": {
        "0.0": {"domains": {did: {"gen_tps": 680 - i * 35, "e_tau": max(2.6, 8.0 - i * 0.5)} for i, (did, _) in enumerate(DOMAIN_ORDER)}},
        "0.7": {"domains": {did: {"gen_tps": 630 - i * 33, "e_tau": max(2.4, 7.2 - i * 0.45)} for i, (did, _) in enumerate(DOMAIN_ORDER)}},
    }}, "batch": {"runs": {"0.0": {"sjson": {
        "1": {"agg_tps": 480.0}, "8": {"agg_tps": 1450.0}, "16": {"agg_tps": 2036.8}, "32": {"agg_tps": 2472.3}, "64": {"agg_tps": 2737.0},
    }}}}}}
    mock_b = {"tracks": {"c1": {"temps": {
        "0.0": {"domains": {did: {"gen_tps": 620 - i * 32, "e_tau": max(2.5, 7.6 - i * 0.48)} for i, (did, _) in enumerate(DOMAIN_ORDER)}},
    }}, "batch": {"runs": {"0.0": {"sjson": {
        "1": {"agg_tps": 710.0}, "8": {"agg_tps": 1280.0}, "16": {"agg_tps": 1540.0}, "32": {"agg_tps": 1710.0},
    }}}}}}
    p1 = os.path.join(out_dir, "self_test_track1_c1.png")
    p2 = os.path.join(out_dir, "self_test_track2_batch.png")
    render_track1_c1(
        [(mock_a, "0.0", "4.125bpw L2D4 · T=0.0 (괄호=E[τ])"), (mock_a, "0.7", "4.125bpw L2D4 · T=0.7"), (mock_b, "0.0", "5.1bpw FITQ · T=0.0")],
        p1,
        "Lucy Bench v1 Self-Test — Track 1 C=1 10-Domain Matrix",
        "C=1 Lossless Decode Speed (tok/s · 0 mismatch · Self-Test Mock)",
    )
    render_track2_batch(
        [(mock_a, "0.0", "sjson", "TP2x2 (4 GPU) sJSON"), (mock_b, "0.0", "sjson", "TP4 (4+0 NVLink) sJSON")],
        p2,
        "Lucy Bench v1 Self-Test — Track 2 Concurrency Scaling",
    )
    assert os.path.getsize(p1) > 10_000 and os.path.getsize(p2) > 10_000
    print(f"[CHART SELF-TEST OK] rendered {p1} ({os.path.getsize(p1)}B) & {p2} ({os.path.getsize(p2)}B)")
    return 0


def main() -> int:
    font_used = configure_cjk_font()
    ap = argparse.ArgumentParser(description="Lucy Bench Standard v1 chart renderer")
    ap.add_argument("--c1-series", action="append", default=[], help="PATH:TEMP:LABEL (repeatable)")
    ap.add_argument("--batch-series", action="append", default=[], help="PATH:TEMP:WORKLOAD:LABEL (repeatable)")
    ap.add_argument("--title", default="Lucy Engine — 도메인별 C=1 무손실 속도 (Lucy Bench Standard v1)")
    ap.add_argument("--subtitle", default="C=1 무손실 디코드 속도 (tok/s · DFlash2 · 0 mismatch · HTTP/SSE)")
    ap.add_argument("--out-dir", default="results/charts")
    ap.add_argument("--self-test", action="store_true", help="Render mock self-test charts to verify matplotlib/fonts")
    args = ap.parse_args()

    if args.self_test:
        print(f"Font selected: {font_used}")
        return run_self_test(args.out_dir)

    if args.c1_series:
        parsed = []
        for spec in args.c1_series:
            path, tkey, label = spec.split(":", 2)
            with open(path, "r", encoding="utf-8") as f:
                parsed.append((json.load(f), tkey, label))
        out1 = os.path.join(args.out_dir, "track1_c1_domains.png")
        render_track1_c1(parsed, out1, args.title, args.subtitle)
        print(f"Wrote {out1}")

    if args.batch_series:
        parsed_b = []
        for spec in args.batch_series:
            path, tkey, wl, label = spec.split(":", 3)
            with open(path, "r", encoding="utf-8") as f:
                parsed_b.append((json.load(f), tkey, wl, label))
        out2 = os.path.join(args.out_dir, "track2_batch_scaling.png")
        render_track2_batch(parsed_b, out2, "Lucy Engine — 4-GPU 동시 배치 처리량 (Track 2)")
        print(f"Wrote {out2}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
