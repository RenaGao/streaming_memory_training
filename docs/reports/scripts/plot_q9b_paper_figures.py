#!/usr/bin/env python3
"""Generate publication-grade paper figures for Qwen3.5-9B clean full-103 LVBench suite.

Reads summary_q9b_103.json from sync_and_eval_q9b.py and writes crisp white-background
300 DPI PNG + vector PDF figures to <fig-dir>.
"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
    "legend.fontsize": 8.8,
})

C_GRAY = "#6B7280"
C_LIGHT = "#9CA3AF"
C_SLATE = "#374151"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GREEN = "#059669"
C_INDIGO = "#4F46E5"


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] saved {name}.png / .pdf")


def fig1_main_comparison(M, out_dir):
    """Main 3-tier comparison at 8K (+ Full KV & Q-only): raw 4-cyc and bias-free lsum."""
    order = [
        ("q9b_qonly",         "Question\nonly",       C_LIGHT),
        ("q9b_rec_8k",        "Recent\n(8K)",         C_GRAY),
        ("q9b_rec_vis_8k",    "Recent\n+vis",         C_GRAY),
        ("q9b_rand_8k",       "Random\n(8K)",         C_SLATE),
        ("q9b_rand_vis_8k",   "Random\n+vis",         C_SLATE),
        ("q9b_deltas_8k",     "DeltaS\n(8K)",         C_PURPLE),
        ("q9b_base_8k",       "Later-Use\nbase",      C_ORANGE),
        ("q9b_sall_8k",       "Shared\nonly",         C_INDIGO),
        ("q9b_vnorm_only_8k", "vs +\n||V||",          C_TEAL),
        ("q9b_gvn_sn05_8k",   "gvn_\nsn05",           C_GREEN),
        ("q9b_fullkv",        "Full KV\n(ceiling)",   C_RED),
    ]
    rows = [(mid, lab, col) for mid, lab, col in order if mid in M]
    if len(rows) < 4:
        return
    x = np.arange(len(rows))
    w = 0.37
    c4 = [M[r[0]]["c4_pct"] for r in rows]
    ls = [M[r[0]]["lsum_pct"] for r in rows]
    cols = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    b1 = ax.bar(x - w / 2, c4, width=w, color=cols, alpha=0.88, edgecolor="#1F2937", linewidth=0.6, label="4-cyclic mean")
    b2 = ax.bar(x + w / 2, ls, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.1, hatch="//", label="4-order logit-sum (lsum)")
    if "q9b_base_8k" in M:
        ax.axhline(M["q9b_base_8k"]["c4_pct"], color=C_ORANGE, linestyle=":", linewidth=1.2, alpha=0.85)
        ax.axhline(M["q9b_base_8k"]["lsum_pct"], color=C_ORANGE, linestyle="--", linewidth=1.0, alpha=0.65)
    for bar, val in zip(b1, c4):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111827")
    for bar, val in zip(b2, ls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, color="#374151")
    # Tier dividers
    ax.axvline(5.5, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.axvline(6.5, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.axvline(9.5, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ymax = max(c4 + ls) + 12
    ax.text(3.3, ymax - 8.2, "Without Later-Use (8K)", ha="center", va="top", fontsize=9.0, color="#4B5563", fontweight="bold")
    ax.text(8.0, ymax - 2.2, "Later-Use + Retention Variants (8K)", ha="center", va="top", fontsize=9.0, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in rows])
    ax.set_ylabel("LVBench Accuracy (%)")
    ax.set_title("Qwen3.5-9B Full LVBench (103 Videos, 1,549 Q): Three-Tier Comparison at 8K Budget")
    ax.set_ylim(20, ymax)
    ax.legend(loc="upper left", ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, out_dir, "fig1_q9b_main_comparison")


def fig2_budget_scaling(M, out_dir):
    """KV budget scaling curve across 2K, 4K, 8K (4-cyclic mean and logit-sum)."""
    series = [
        ("Recent (no Later-Use)",  ["q9b_rec_2k", "q9b_rec_4k", "q9b_rec_8k"],             C_LIGHT,  "v", ":",  -11),
        ("Random (no Later-Use)",  ["q9b_rand_2k", "q9b_rand_4k", "q9b_rand_8k"],          C_GRAY,   "s", "--", -11),
        ("Later-Use base",         ["q9b_base_2k", "q9b_base_4k", "q9b_base_8k"],          C_ORANGE, "o", "-",  -12),
        ("visual_shared (sink=8)", ["q9b_vs_s8_2k", "q9b_vs_s8_4k", "q9b_vs_s8_8k"],       C_TEAL,   "^", "-",  +7),
        ("gate_vn",                ["q9b_gate_vn_2k", "q9b_gate_vn_4k", "q9b_gate_vn_8k"], C_BLUE,   "D", "-",  +7),
        ("gvn_sn05",               ["q9b_gvn_sn05_2k", "q9b_gvn_sn05_4k", "q9b_gvn_sn05_8k"], C_GREEN, "P", "-", +8),
    ]
    xs_all = [2, 4, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    for ax, metric, title in [
        (axes[0], "c4_pct", "4-Cyclic Mean Accuracy"),
        (axes[1], "lsum_pct", "4-Order Logit-Sum (lsum) Accuracy"),
    ]:
        for lab, keys, col, mk, ls_, dy in series:
            pts = [(x, M[k][metric]) for x, k in zip(xs_all, keys) if k in M and M[k]["n_videos"] >= 10]
            if not pts:
                continue
            px, py = zip(*pts)
            lw = 2.3 if col in (C_ORANGE, C_BLUE, C_GREEN, C_TEAL) else 1.6
            ax.plot(px, py, marker=mk, linestyle=ls_, color=col, linewidth=lw, markersize=6.5, label=lab)
            # Annotate only key curves (base, gvn_sn05, Random, Recent) to keep chart spotless
            if col in (C_ORANGE, C_GREEN, C_GRAY, C_LIGHT):
                for x0, y0 in pts:
                    dy_use = +8 if (col == C_GRAY and x0 == 8) else dy
                    ax.annotate(f"{y0:.1f}", (x0, y0), textcoords="offset points", xytext=(0, dy_use), ha="center", fontsize=8.1, fontweight="bold" if col in (C_ORANGE, C_GREEN) else "normal", color=col)
        if "q9b_fullkv" in M and M["q9b_fullkv"]["n_videos"] >= 10:
            fk = M["q9b_fullkv"][metric]
            ax.axhline(fk, color=C_RED, linestyle="-.", linewidth=1.5, label="Full KV (unbounded)")
            ax.text(2.05, fk + 0.6, f"Full KV {fk:.1f}%", fontsize=8.2, fontweight="bold", color=C_RED, va="bottom")
        if "q9b_deltas_8k" in M and M["q9b_deltas_8k"]["n_videos"] >= 10:
            ds = M["q9b_deltas_8k"][metric]
            ax.scatter([8], [ds], color=C_PURPLE, marker="*", s=150, zorder=5, label="DeltaS (8K)")
            ax.annotate(f"{ds:.1f}", (8, ds), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.0, fontweight="bold", color=C_PURPLE)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8])
        ax.set_xticklabels(["2K", "4K", "8K"])
        ax.set_xlim(1.75, 9.5)
        ax.set_ylim(32, 68)
        ax.set_xlabel("Average KV Budget per Full-Attention Layer")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("LVBench Accuracy (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=8.6)
    fig.suptitle("Qwen3.5-9B KV Budget Scaling on LVBench (103 Videos, 1,549 Q)", fontsize=12.2, fontweight="bold", y=1.01)
    save(fig, out_dir, "fig2_q9b_budget_scaling")


def fig3_ablation_ladder(M, out_dir):
    """Horizontal delta forest plot with 95% video-bootstrap CI vs Later-Use base (8K)."""
    order = [
        ("q9b_sall_8k",       "Shared only (nv=1.0, keeps timestamps)"),
        ("q9b_base_nv0_8k",   "Per-head nv=0 (no cross-layer share)"),
        ("q9b_sink23_8k",     "visual_shared (sink=23)"),
        ("q9b_vs_s8_8k",      "visual_shared (default, sink=8)"),
        ("q9b_gate_only_8k",  "+ query gate only"),
        ("q9b_vnorm_only_8k", "+ value norm ||V|| only"),
        ("q9b_gate_vn_8k",    "+ gate_vn"),
        ("q9b_snorm10_8k",    "+ snorm 1.0 only"),
        ("q9b_gvn_sn05_8k",   "+ gvn_sn05"),
    ]
    rows = [(k, lab) for k, lab in order if k in M and "vs_base_8k" in M[k]]
    if len(rows) < 2:
        return
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    for ax, metric, title, col in [
        (axes[0], "c4", "Δ 4-Cyclic Correct Q vs. base_8k [95% CI]", C_BLUE),
        (axes[1], "lsum", "Δ Logit-Sum (lsum) Correct Q vs. base_8k [95% CI]", C_GREEN),
    ]:
        deltas = [M[k]["vs_base_8k"][metric]["delta"] for k, _ in rows]
        lo = [M[k]["vs_base_8k"][metric]["delta"] - M[k]["vs_base_8k"][metric]["lo"] for k, _ in rows]
        hi = [M[k]["vs_base_8k"][metric]["hi"] - M[k]["vs_base_8k"][metric]["delta"] for k, _ in rows]
        ax.axvline(0, color="#111827", linestyle="--", linewidth=1.0)
        ax.errorbar(deltas, y, xerr=[lo, hi], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.5)
        xmin = min(d - l for d, l in zip(deltas, lo))
        xmax = max(d + h for d, h in zip(deltas, hi))
        span = max(10.0, xmax - xmin)
        ax.set_xlim(xmin - 0.12 * span, xmax + 0.24 * span)
        for yi, d, hi_v in zip(y, deltas, hi):
            ax.text(d + hi_v + 0.025 * span, yi, f"{d:+.1f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#111827")
        ax.set_xlabel("Paired Difference (Questions, 10k Video Bootstrap)")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Qwen3.5-9B 8K Causal Ablation Ladder vs. Original Later-Use (103 Videos)", fontsize=12.2, fontweight="bold", y=1.01)
    save(fig, out_dir, "fig3_q9b_ablation_ladder")


def fig4_nonvis_and_coverage(M, out_dir):
    """Panel A: Per-layer non-vis sinks on base (8K/4K/2K) & sall; Panel B: Cross-layer visual union tradeoff."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Per-layer non-visual occupancy
    ax = axes[0]
    layers = ["L3_h0", "L7_h0", "L11_h0", "L15_h0"]
    buds = [
        ("q9b_base_8k", "base 8K", C_ORANGE),
        ("q9b_base_4k", "base 4K", C_RED),
        ("q9b_base_2k", "base 2K", "#7F1D1D"),
        ("q9b_sall_8k", "sall 8K", C_INDIGO),
    ]
    avail = [(k, lab, col) for k, lab, col in buds if k in M and M[k]["diag"].get("per_layer")]
    if avail:
        x = np.arange(len(layers))
        w = 0.20
        for idx, (k, lab, col) in enumerate(avail):
            pl = M[k]["diag"]["per_layer"]
            vals = [pl.get(l, {}).get("nv_pct", 0.0) for l in layers]
            offs = (idx - (len(avail) - 1) / 2.0) * w
            bars = ax.bar(x + offs, vals, width=w, color=col, alpha=0.88, label=lab)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["Layer 3", "Layer 7", "Layer 11", "Layer 15"])
        ax.set_ylabel("Non-Visual Delimiter Occupancy (%)")
        ax.set_title("Non-Visual Hijacking Concentrates in Layer 3")
        ax.set_ylim(0, 92)
        ax.legend(loc="upper right", fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Cross-layer unique visual union (K tokens) across 2K / 4K / 8K
    ax = axes[1]
    groups = [
        ("8K", [("base", "q9b_base_8k", C_ORANGE), ("nv0 (per-head)", "q9b_base_nv0_8k", C_BLUE), ("sall", "q9b_sall_8k", C_INDIGO), ("ours (shared)", "q9b_gvn_sn05_8k", C_GREEN)]),
        ("4K", [("base", "q9b_base_4k", C_ORANGE), ("ours (shared)", "q9b_gvn_sn05_4k", C_GREEN)]),
        ("2K", [("base", "q9b_base_2k", C_ORANGE), ("ours (shared)", "q9b_gvn_sn05_2k", C_GREEN)]),
    ]
    bar_x, bar_h, bar_c, bar_l = [], [], [], []
    pos = 0.0
    tick_pos, tick_lab = [], []
    for glabel, items in groups:
        xs_g = []
        for lab, k, col in items:
            if k in M and M[k]["diag"].get("unique_vis_union_mean"):
                bar_x.append(pos)
                bar_h.append(M[k]["diag"]["unique_vis_union_mean"] / 1000.0)
                bar_c.append(col)
                bar_l.append(lab)
                xs_g.append(pos)
                pos += 0.85
        if xs_g:
            tick_pos.append(float(np.mean(xs_g)))
            tick_lab.append(glabel)
            pos += 0.8
    seen = set()
    for bx, bh, bc, bl in zip(bar_x, bar_h, bar_c, bar_l):
        lbl = bl if bl not in seen else None
        seen.add(bl)
        ax.bar(bx, bh, width=0.72, color=bc, alpha=0.88, edgecolor="#1F2937", linewidth=0.5, label=lbl)
        ax.text(bx, bh + 0.8, f"{bh:.1f}K", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab)
    ax.set_xlabel("Average KV Budget")
    ax.set_ylabel("4-Layer Unique Visual Token Union (×1,000)")
    ax.set_title("Coverage vs. Alignment: Shared Ranking Halves Union")
    ax.set_ylim(0, max(bar_h) * 1.18 if bar_h else 45)
    ax.legend(loc="upper right", fontsize=8.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, out_dir, "fig4_q9b_nonvis_sinks")


def fig5_task_and_duration_breakdown(M, out_dir):
    """Per-task and per-duration-quartile lsum comparison (base_8k vs sall vs vnorm vs gvn_sn05 vs Full KV)."""
    if "q9b_base_8k" not in M:
        return
    cands = [
        ("q9b_base_8k",       "base (8K)",      C_ORANGE),
        ("q9b_sall_8k",       "sall (8K)",      C_INDIGO),
        ("q9b_vnorm_only_8k", "vs+||V|| (8K)",  C_BLUE),
        ("q9b_gvn_sn05_8k",   "gvn_sn05 (8K)",  C_GREEN),
        ("q9b_fullkv",        "Full KV",        C_RED),
    ]
    cands = [(k, lab, col) for k, lab, col in cands if k in M and M[k]["n_videos"] >= 10]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # Panel A: 6 LVBench tasks (lsum)
    ax = axes[0]
    tasks = sorted(M["q9b_base_8k"]["by_task"].keys())
    short_t = {
        "entity recognition": "Entity\n(560)",
        "event understanding": "Event\n(526)",
        "key information retrieval": "Key Info\n(196)",
        "reasoning": "Reason\n(147)",
        "summarization": "Summary\n(55)",
        "temporal grounding": "Temporal\n(65)",
    }
    x = np.arange(len(tasks))
    w = 0.80 / len(cands)
    for idx, (k, lab, col) in enumerate(cands):
        vals = [M[k]["by_task"].get(t, {}).get("lsum", 0.0) for t in tasks]
        offs = (idx - (len(cands) - 1) / 2.0) * w
        ax.bar(x + offs, vals, width=w, color=col, alpha=0.88, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([short_t.get(t, t) for t in tasks])
    ax.set_ylabel("4-Order Logit-Sum Accuracy (%)")
    ax.set_title("Per-Task Ceiling: Key Info Beats Full KV, Temporal Lags")
    ax.set_ylim(30, 84)
    ax.legend(loc="upper right", fontsize=7.9, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Duration quartiles Q1..Q4
    ax = axes[1]
    quarts = ["Q1", "Q2", "Q3", "Q4"]
    for k, lab, col in cands:
        pts = [(i, M[k]["by_quart"][q]["lsum"]) for i, q in enumerate(quarts) if q in M[k]["by_quart"]]
        if pts:
            px, py = zip(*pts)
            lw = 2.4 if k in ("q9b_base_8k", "q9b_fullkv", "q9b_sall_8k", "q9b_gvn_sn05_8k") else 1.8
            ls_ = "-." if k == "q9b_fullkv" else "-"
            ax.plot(px, py, marker="o", linestyle=ls_, color=col, linewidth=lw, markersize=6.2, label=lab)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1 (30-41m)", "Q2 (42-61m)", "Q3 (61-90m)", "Q4 (90-140m)"])
    ax.set_xlabel("LVBench Video Duration Quartile")
    ax.set_ylabel("4-Order Logit-Sum Accuracy (%)")
    ax.set_title("Duration Scaling: Gains Concentrate in Q3–Q4")
    ax.set_ylim(50, 74)
    ax.legend(loc="upper right", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, out_dir, "fig5_q9b_task_duration")


def fig6_2x2_factorial_and_debias(M, out_dir):
    """Panel A: 2x2 factorial (Later-Use x Visual-Only); Panel B: Equal-footing lenses & ANOVA check."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: 2x2 factorial on 8K (lsum)
    ax = axes[0]
    pairs = [
        ("Recent", "q9b_rec_8k", "q9b_rec_vis_8k"),
        ("Random", "q9b_rand_8k", "q9b_rand_vis_8k"),
        ("Later-Use", "q9b_base_8k", "q9b_gvn_sn05_8k"),
    ]
    avail = [(lab, k0, k1) for lab, k0, k1 in pairs if k0 in M and k1 in M]
    if avail:
        x = np.arange(len(avail))
        w = 0.34
        y0 = [M[k0]["lsum_pct"] for _, k0, _ in avail]
        y1 = [M[k1]["lsum_pct"] for _, _, k1 in avail]
        b0 = ax.bar(x - w / 2, y0, width=w, color=C_GRAY, alpha=0.82, label="Raw stream (with non-vis)")
        b1 = ax.bar(x + w / 2, y1, width=w, color=C_GREEN, alpha=0.88, label="Visual-only (+ gvn_sn05 for LU)")
        for b, v in zip(b0, y0):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6)
        for b, v in zip(b1, y1):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in avail])
        ax.set_ylabel("4-Order Logit-Sum Accuracy (%)")
        ax.set_title("2×2 Control: Visual Cleanup Only Helps Later-Use")
        ax.set_ylim(25, max(y0 + y1) + 12)
        ax.legend(loc="upper left", fontsize=8.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Equal-footing lenses on 8K (shows q_deb/oracle vs lsum separation clearly)
    ax = axes[1]
    lenses = [
        ("o0_pct", "Orig o0"),
        ("c4_pct", "4-cyc"),
        ("causal_pct", "causal"),
        ("loo_pct", "LOO"),
        ("oracle_pct", "q_deb"),
        ("lsum_pct", "lsum"),
    ]
    models = [
        ("q9b_base_8k",       "base_8k",     C_ORANGE, "o"),
        ("q9b_sall_8k",       "sall_8k",     C_INDIGO, "s"),
        ("q9b_vnorm_only_8k", "vnorm_8k",    C_BLUE,   "^"),
        ("q9b_gvn_sn05_8k",   "gvn_sn05_8k", C_GREEN,  "P"),
    ]
    for k, lab, col, mk in models:
        if k not in M:
            continue
        ys = [M[k][mkey] for mkey, _ in lenses]
        an = M[k].get("anova") or {}
        tag_s = f"{lab} (int={an['std_int']:.2f})" if "std_int" in an else lab
        ax.plot(range(len(lenses)), ys, marker=mk, color=col, linewidth=2.2, markersize=6.3, label=tag_s)
    ax.set_xticks(range(len(lenses)))
    ax.set_xticklabels([l[1] for l in lenses])
    ax.set_ylabel("LVBench Accuracy (%)")
    ax.set_title("Evaluation Lenses: Single-Order Debiasing vs. lsum")
    ax.set_ylim(55.5, 61.5)
    ax.legend(loc="upper left", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, out_dir, "fig6_q9b_2x2_and_debias")


def fig7_stage2_rootcause(M, out_dir):
    """Stage 2 Root-Cause Verification (Full 103v, 1,549 Q): Temporal rescue + Pareto stability."""
    needed = ["q9b_base_8k", "q9b_gvn_sn05_8k", "rc_delim_sall_8k", "rc_asym_l3_8k", "rc_delim_asym_skel15_8k", "q9b_fullkv"]
    if not all(k in M for k in needed):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Temporal Grounding (65 Q, lsum & 4-cyc) showing Stage 2 rescue
    ax = axes[0]
    t_order = [
        ("q9b_base_8k",             "base\n(8K)",        C_ORANGE),
        ("q9b_vnorm_only_8k",       "vs+||V||\n(nv=0)",  C_LIGHT),
        ("q9b_gvn_sn05_8k",         "gvn_sn05\n(nv=0)",  C_GRAY),
        ("rc_delim_sall_8k",        "delim_\nsall",      C_BLUE),
        ("rc_asym_l3_8k",           "asym_l3\n(35K u)",  C_TEAL),
        ("rc_delim_asym_skel15_8k", "delim+asym\n+sk15", C_GREEN),
        ("q9b_fullkv",              "Full KV\n(ceil)",   C_RED),
    ]
    x = np.arange(len(t_order))
    w = 0.36
    y_ls = [M[k]["by_task"]["temporal grounding"]["lsum"] for k, _, _ in t_order]
    y_4c = [M[k]["by_task"]["temporal grounding"]["c4"] for k, _, _ in t_order]
    cols = [c for _, _, c in t_order]
    b1 = ax.bar(x - w / 2, y_4c, width=w, color=cols, alpha=0.88, edgecolor="#1F2937", linewidth=0.5, label="4-cyclic")
    b2 = ax.bar(x + w / 2, y_ls, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.1, hatch="//", label="lsum")
    ax.axhline(M["q9b_base_8k"]["by_task"]["temporal grounding"]["lsum"], color=C_ORANGE, linestyle="--", linewidth=1.0, alpha=0.75)
    for b, v in zip(b1, y_4c):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, v in zip(b2, y_ls):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, color="#374151")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in t_order], fontsize=8.4)
    ax.set_ylabel("Temporal Grounding Accuracy (%)")
    ax.set_title("Timestamp Preservation Rescues Temporal Grounding")
    ax.set_ylim(30, 72)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Pareto Frontier — Base Regressions (-reg/825) vs Interaction Noise std(int), sized by q_deb!
    ax = axes[1]
    pts = [
        ("q9b_vs_s8_8k",            "vs_s8",            C_LIGHT,  "o", (-4, +8)),
        ("q9b_vnorm_only_8k",       "vs+||V||",         C_GRAY,   "s", (+8, +4)),
        ("q9b_gvn_sn05_8k",         "gvn_sn05",         C_PURPLE, "P", (+8, -10)),
        ("q9b_sall_8k",             "sall",             C_INDIGO, "D", (+8, -2)),
        ("q9b_base_nv0_8k",         "base_nv0",         C_ORANGE, "^", (+8, +2)),
        ("rc_delim_sall_8k",        "delim_sall",       C_BLUE,   "*", (-42, -13)),
        ("rc_kfskel20_asym_8k",     "kfskel20_asym",    C_TEAL,   "v", (+8, +3)),
        ("rc_asym_l3_8k",           "asym_l3",          "#047857","h", (+10, +12)),
        ("rc_delim_asym_skel15_8k", "delim+asym+sk15",  C_GREEN,  "X", (+12, -18)),
    ]
    for k, lab, col, mk, (dx, dy) in pts:
        if k not in M or "fk_decomp" not in M[k]:
            continue
        reg = M[k]["fk_decomp"]["regress_11"]
        si = M[k]["anova"]["std_int"]
        qd = M[k]["oracle_pct"]
        sz = 140 if k.startswith("rc_") else 85
        ax.scatter([reg], [si], color=col, marker=mk, s=sz, edgecolor="#111827", linewidth=0.7, zorder=4)
        ax.annotate(f"{lab}\n(q_deb {qd:.2f}%)", (reg, si), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.6, fontweight="bold" if k.startswith("rc_") else "normal", color="#111827")
    ax.axhline(M["q9b_fullkv"]["anova"]["std_int"], color=C_RED, linestyle="-.", linewidth=1.2, label=f"Full KV noise ({M['q9b_fullkv']['anova']['std_int']:.3f})")
    ax.set_xlabel("Regressions on Questions Solved by base_8k (lower is better)")
    ax.set_ylabel("4-Order Interaction Noise std(int) (lower is better)")
    ax.set_title("Stage 2 Cuts Regressions in Half & Restores Full-KV Stability")
    ax.set_xlim(18, 56)
    ax.set_ylim(0.410, 0.494)
    ax.legend(loc="upper left", fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, out_dir, "fig7_q9b_stage2_rootcause")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(os.path.dirname(__file__), "..", "data", "summary_q9b_103.json"))
    ap.add_argument("--fig-dir", default=os.path.join(os.path.dirname(__file__), "..", "figures"))
    args = ap.parse_args()
    data = json.load(open(args.summary))
    M = data["methods"]
    fig1_main_comparison(M, args.fig_dir)
    fig2_budget_scaling(M, args.fig_dir)
    fig3_ablation_ladder(M, args.fig_dir)
    fig4_nonvis_and_coverage(M, args.fig_dir)
    fig5_task_and_duration_breakdown(M, args.fig_dir)
    fig6_2x2_factorial_and_debias(M, args.fig_dir)
    fig7_stage2_rootcause(M, args.fig_dir)
    print("ALL_FIGURES_DONE")


if __name__ == "__main__":
    main()
