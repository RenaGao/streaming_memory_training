#!/usr/bin/env python3
"""Generate publication-grade Stage 2 Root-Cause ('治本') comparison figure (Fig 7)
and re-render all 7 figures from the complete 33-run summary_q9b_103.json."""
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
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
    "legend.fontsize": 8.6,
})

C_ORANGE = "#D97706"
C_INDIGO = "#4F46E5"
C_BLUE = "#2563EB"
C_GREEN = "#059669"
C_TEAL = "#0D9488"
C_PURPLE = "#7C3AED"
C_RED = "#DC2626"
C_SLATE = "#374151"


def main():
    summary_p = os.path.join(os.path.dirname(__file__), "..", "data", "summary_q9b_103.json")
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    M = json.load(open(summary_p))["methods"]

    # 3-panel Stage 2 Root-Cause Diagnosis Figure (full 103 videos, 1,549 Q):
    # Panel A: Temporal Grounding Recovery (4-cyc & lsum across Stage 1 vs Stage 2 vs Full KV)
    # Panel B: Stability & Regression Frontier (Full KV regressions vs Interaction Noise std(int), sized by lsum gain)
    # Panel C: 8K/4K/2K Stage 2 (rc_delim_sall) vs Stage 1 (gvn_sn05) vs base (4-cyc)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # --- Panel A: Temporal Grounding (65 Q, all 103 videos) ---
    ax = axes[0]
    items_a = [
        ("q9b_gvn_sn05_8k",         "gvn_sn05\n(nv=0+sn)",  C_GREEN),
        ("q9b_vnorm_only_8k",       "vs+||V||\n(nv=0)",     C_BLUE),
        ("q9b_base_8k",             "Later-Use\nbase",      C_ORANGE),
        ("rc_asym_l3_8k",           "asym_L3\n(delim)",     C_TEAL),
        ("rc_delim_asym_skel15_8k", "asym+15%\nKF-skel",    C_PURPLE),
        ("rc_delim_sall_8k",        "delim_sall\n(+||V||)", C_INDIGO),
        ("q9b_fullkv",              "Full KV\n(ceiling)",   C_RED),
    ]
    x = np.arange(len(items_a))
    w = 0.37
    t4 = [M[k]["by_task"]["temporal grounding"]["c4"] for k, _, _ in items_a]
    tl = [M[k]["by_task"]["temporal grounding"]["lsum"] for k, _, _ in items_a]
    cols = [c for _, _, c in items_a]
    b1 = ax.bar(x - w / 2, t4, width=w, color=cols, alpha=0.88, edgecolor="#1F2937", linewidth=0.5, label="4-cyclic")
    b2 = ax.bar(x + w / 2, tl, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.1, hatch="//", label="lsum")
    ax.axhline(M["q9b_base_8k"]["by_task"]["temporal grounding"]["lsum"], color=C_ORANGE, linestyle="--", linewidth=1.0, alpha=0.75)
    for b, v in zip(b1, t4):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for b, v in zip(b2, tl):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#374151")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in items_a], fontsize=8.1)
    ax.set_ylabel("Temporal Grounding Accuracy (%)")
    ax.set_title("A. Timestamp Preservation Rescues Temporal")
    ax.set_ylim(32, 70)
    ax.legend(loc="upper left", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel B: Regressions vs Interaction Noise std(int) ---
    ax = axes[1]
    pts_b = [
        ("q9b_vs_s8_8k",            "vs_s8 (S1)",           C_SLATE,  "v", (6, -12)),
        ("q9b_vnorm_only_8k",       "vnorm (S1)",           C_BLUE,   "^", (-6, 8)),
        ("q9b_gvn_sn05_8k",         "gvn_sn05 (S1)",        C_GREEN,  "P", (6, -12)),
        ("q9b_sall_8k",             "sall (S1)",            C_ORANGE, "s", (-16, -24)),
        ("q9b_base_nv0_8k",         "nv0 per-head (S1)",    "#6B7280","D", (7, 4)),
        ("rc_delim_sall_8k",        "delim_sall (S2)",      C_INDIGO, "o", (7, 5)),
        ("rc_asym_l3_8k",           "asym_L3 (S2)",         C_TEAL,   "o", (10, 12)),
        ("rc_kfskel20_asym_8k",     "kfskel20_asym (S2)",   "#9333EA","*", (8, 3)),
        ("rc_delim_asym_skel15_8k", "delim_asym_sk15 (S2)", C_PURPLE, "o", (12, -18)),
    ]
    for k, lab, col, mk, (dx, dy) in pts_b:
        reg = M[k]["fk_decomp"]["regress_11"]
        si = M[k]["anova"]["std_int"]
        dl = M[k]["vs_base_8k"]["lsum"]["delta"]
        sz = 110 if "S2" in lab else 75
        ax.scatter([reg], [si], color=col, marker=mk, s=sz, edgecolor="#111827", linewidth=0.7, zorder=5)
        ax.annotate(f"{lab}\n(lsum {dl:+.0f}Q)", (reg, si), textcoords="offset points", xytext=(dx, dy), fontsize=7.6, color=col, fontweight="bold" if "S2" in lab else "normal")
    ax.axhline(M["q9b_fullkv"]["anova"]["std_int"], color=C_RED, linestyle="-.", linewidth=1.2, alpha=0.8)
    ax.text(47.2, M["q9b_fullkv"]["anova"]["std_int"] + 0.0012, "Full KV std(int)=0.425", ha="right", va="bottom", fontsize=7.8, color=C_RED)
    ax.set_xlabel("Regressions on (Full KV OK, base OK) Q (Lower = Better)")
    ax.set_ylabel("4-Order Interaction Noise std(int) (Lower = Better)")
    ax.set_title("B. Asymmetric L3 + Skeleton Halves Regressions")
    ax.set_xlim(21, 50)
    ax.set_ylim(0.415, 0.490)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: 8K / 4K / 2K Stage 2 vs Stage 1 vs base (4-cyc & q_deb) ---
    ax = axes[2]
    xs = [2, 4, 8]
    for lab, keys, col, mk, ls_ in [
        ("Later-Use base",         ["q9b_base_2k", "q9b_base_4k", "q9b_base_8k"],             C_ORANGE, "o", "--"),
        ("Stage 1: gvn_sn05",      ["q9b_gvn_sn05_2k", "q9b_gvn_sn05_4k", "q9b_gvn_sn05_8k"], C_GREEN,  "P", "-"),
        ("Stage 2: delim_sall",    ["rc_delim_sall_2k", "rc_delim_sall_4k", "rc_delim_sall_8k"], C_INDIGO, "D", "-"),
    ]:
        ys = [M[k]["c4_pct"] for k in keys]
        ax.plot(xs, ys, marker=mk, linestyle=ls_, color=col, linewidth=2.3, markersize=6.8, label=lab)
        for x0, y0 in zip(xs, ys):
            dy = -13 if col == C_ORANGE else (+7 if (col == C_INDIGO and x0 == 8) or (col == C_GREEN and x0 != 8) else -13)
            if col == C_INDIGO and x0 == 4: dy = -13
            if col == C_INDIGO and x0 == 2: dy = -13
            if col == C_ORANGE and x0 == 2: dy = -13
            if col == C_INDIGO and x0 == 2:
                ax.annotate(f"{y0:.1f}", (x0, y0), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=7.8, fontweight="bold", color=col)
            elif col == C_INDIGO and x0 == 4:
                ax.annotate(f"{y0:.1f}", (x0, y0), textcoords="offset points", xytext=(12, -2), ha="left", fontsize=7.8, fontweight="bold", color=col)
            elif col == C_GREEN and x0 == 8:
                ax.annotate(f"{y0:.1f}", (x0, y0), textcoords="offset points", xytext=(-14, -2), ha="right", fontsize=7.8, fontweight="bold", color=col)
            else:
                ax.annotate(f"{y0:.1f}", (x0, y0), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.9, fontweight="bold", color=col)
    fk4 = M["q9b_fullkv"]["c4_pct"]
    ax.axhline(fk4, color=C_RED, linestyle="-.", linewidth=1.3, label=f"Full KV ({fk4:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8])
    ax.set_xticklabels(["2K", "4K", "8K"])
    ax.set_xlim(1.75, 9.6)
    ax.set_ylim(47, 64)
    ax.set_xlabel("Average KV Budget per Full-Attention Layer")
    ax.set_ylabel("4-Cyclic Mean Accuracy (%)")
    ax.set_title("C. Budget Scaling: Stage 2 vs. Stage 1")
    ax.legend(loc="lower right", fontsize=8.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Stage 2 Root-Cause Full-103 Evaluation on Qwen3.5-9B (103 Videos, 1,549 Q)", fontsize=12.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig7_q9b_stage2_rootcause.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig7_q9b_stage2_rootcause.png/.pdf")


if __name__ == "__main__":
    main()
