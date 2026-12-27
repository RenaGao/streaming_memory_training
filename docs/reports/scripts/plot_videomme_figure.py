#!/usr/bin/env python3
"""Generate publication-grade Video-MME Full-900 (Qwen3.5-9B & Qwen3.5-2B) figure (Fig 10).

Reads:
  - docs/reports/data/summary_vmme_9b_2b.json
Writes:
  - docs/reports/figures/fig10_videomme_9b_2b.{png,pdf}
"""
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
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.2,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
    "legend.fontsize": 8.2,
})

C_GRAY = "#6B7280"
C_LIGHT = "#9CA3AF"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GREEN = "#059669"
C_INDIGO = "#4F46E5"

REPORT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(REPORT_DIR, "data")
FIG_DIR = os.path.join(REPORT_DIR, "figures")


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] saved {name}.png")


def main():
    D = json.load(open(f"{DATA_DIR}/summary_vmme_9b_2b.json"))
    M9 = D["qwen35_9b"]["methods"]
    M2 = D["qwen35_2b"]["methods"]

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.9))

    # --- Panel A: Video-MME Long (300 videos, 900 Q) Paired Delta vs Base (2B vs 9B) ---
    ax = axes[0]
    methods = [
        ("Brand",                "Random\n(8K)"),
        ("vs_s8",                "vs_s8\n(nv=0)"),
        ("rc_delim_sall",        "rc_delim\nsall"),
        ("rc_asym_l3",           "rc_asym\nL3"),
        ("rc_delim_asym_skel15", "delim+asym\n+skel15"),
    ]
    x = np.arange(len(methods))
    w = 0.27

    d2_c4 = [M2[k]["by_track"]["long"]["delta_vs_base"]["c4"]["delta_pp"] for k, _ in methods]
    d2_lo = [d2_c4[i] - M2[k]["by_track"]["long"]["delta_vs_base"]["c4"]["ci95"][0] for i, (k, _) in enumerate(methods)]
    d2_hi = [M2[k]["by_track"]["long"]["delta_vs_base"]["c4"]["ci95"][1] - d2_c4[i] for i, (k, _) in enumerate(methods)]

    d9_c4 = [M9[k]["by_track"]["long"]["delta_vs_base"]["c4"]["delta_pp"] for k, _ in methods]
    d9_lo = [d9_c4[i] - M9[k]["by_track"]["long"]["delta_vs_base"]["c4"]["ci95"][0] for i, (k, _) in enumerate(methods)]
    d9_hi = [M9[k]["by_track"]["long"]["delta_vs_base"]["c4"]["ci95"][1] - d9_c4[i] for i, (k, _) in enumerate(methods)]

    d9_ls = [M9[k]["by_track"]["long"]["delta_vs_base"]["lsum"]["delta_pp"] for k, _ in methods]

    b1 = ax.bar(x - w, d2_c4, width=w, color=C_BLUE, alpha=0.90, edgecolor="#1F2937", linewidth=0.5,
                yerr=[d2_lo, d2_hi], capsize=2.2, error_kw=dict(ecolor="#1E3A8A", lw=0.85), label="2B Δ4-cyc (95% CI)")
    b2 = ax.bar(x, d9_c4, width=w, color=C_ORANGE, alpha=0.88, edgecolor="#1F2937", linewidth=0.5,
                yerr=[d9_lo, d9_hi], capsize=2.2, error_kw=dict(ecolor="#92400E", lw=0.85), label="9B Δ4-cyc (95% CI)")
    b3 = ax.bar(x + w, d9_ls, width=w, color=C_TEAL, alpha=0.86, edgecolor="#1F2937", linewidth=0.5, label="9B Δlsum")

    ax.axhline(0, color="#374151", linewidth=0.9)
    for i, (b, v, hi) in enumerate(zip(b1, d2_c4, d2_hi)):
        if v >= 0:
            ax.text(b.get_x() + b.get_width() / 2, v + hi + 0.18, f"{v:+.1f}", ha="center", va="bottom",
                    fontsize=7.4, fontweight="bold", color="#1E3A8A")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v - d2_lo[i] - 0.18, f"{v:+.1f}", ha="center", va="top",
                    fontsize=7.3, color="#1E3A8A")
    # Highlight 9B rc_delim_sall lsum +1.0 cleanly
    ax.text(b3[2].get_x() + b3[2].get_width() / 2, d9_ls[2] + 0.15, "+1.0", ha="center", va="bottom",
            fontsize=7.4, fontweight="bold", color=C_TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in methods], fontsize=8.3)
    ax.set_ylabel("Delta vs. Later-Use Base (pp)")
    ax.set_title("A. Video-MME Long Track (300 Videos, 900 Q)")
    ax.set_ylim(-6.6, 6.4)
    ax.legend(loc="lower right", fontsize=7.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel B: Qwen3.5-2B Across All Tracks (Short / Medium / Long / Overall) ---
    ax = axes[1]
    tracks = [
        ("Short\n(0 evict)", "short"),
        ("Medium\n(300v)",   "medium"),
        ("Long\n(300v)",     "long"),
        ("Overall\n(900v)",  "overall"),
    ]
    xt = np.arange(len(tracks))
    wt = 0.19
    series_2b = [
        ("Random",        "Brand",         C_GRAY),
        ("Later-Use base","base",          C_ORANGE),
        ("rc_delim_sall", "rc_delim_sall", C_INDIGO),
        ("vs_s8 (nv=0)",  "vs_s8",         C_BLUE),
    ]
    for idx, (lab, key, col) in enumerate(series_2b):
        vals = [M2[key]["c4"] if tk == "overall" else M2[key]["by_track"][tk]["c4"] for _, tk in tracks]
        bars = ax.bar(xt + (idx - 1.5) * wt, vals, width=wt, color=col, alpha=0.90, edgecolor="#1F2937", linewidth=0.45, label=lab)
        # Annotate base and vs_s8 on Long and Overall cleanly
        if key in ("base", "vs_s8"):
            for ti in (2, 3):
                v = vals[ti]
                yoff = 0.7 if key == "vs_s8" else 0.7
                ax.text(bars[ti].get_x() + bars[ti].get_width() / 2, v + yoff, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.2,
                        fontweight="bold" if key == "vs_s8" else "normal",
                        color="#1E3A8A" if key == "vs_s8" else "#92400E")

    # Clean callout on 2B Long gain
    ax.annotate("+4.1 pp\n(p<0.0001)", xy=(2 + 1.5 * wt, M2["vs_s8"]["by_track"]["long"]["c4"] + 2.5),
                xytext=(2.18, 59.5), fontsize=7.8, fontweight="bold", color=C_BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95))

    ax.set_xticks(xt)
    ax.set_xticklabels([t[0] for t in tracks], fontsize=8.8)
    ax.set_ylabel("4-Cyclic Accuracy (%)")
    ax.set_title("B. Qwen3.5-2B Across Video-MME Tracks")
    ax.set_ylim(40, 80)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Qwen3.5-9B Across All Tracks (c4 solid + lsum hatched on Long & Overall) ---
    ax = axes[2]
    series_9b = [
        ("Random",        "Brand",         C_GRAY),
        ("Later-Use base","base",          C_ORANGE),
        ("vs_s8 (nv=0)",  "vs_s8",         C_BLUE),
        ("rc_delim_sall", "rc_delim_sall", C_TEAL),
    ]
    for idx, (lab, key, col) in enumerate(series_9b):
        vals = [M9[key]["lsum"] if tk == "overall" else M9[key]["by_track"][tk]["lsum"] for _, tk in tracks]
        bars = ax.bar(xt + (idx - 1.5) * wt, vals, width=wt, color=col, alpha=0.90, edgecolor="#1F2937", linewidth=0.45, label=lab)
        if key in ("base", "rc_delim_sall"):
            for ti in (1, 2, 3):
                v = vals[ti]
                ax.text(bars[ti].get_x() + bars[ti].get_width() / 2, v + 0.65, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.2,
                        fontweight="bold" if key == "rc_delim_sall" else "normal",
                        color=C_TEAL if key == "rc_delim_sall" else "#92400E")

    ax.annotate("+1.0 pp lsum\n(0 reg. on c4)", xy=(2 + 1.5 * wt, M9["rc_delim_sall"]["by_track"]["long"]["lsum"] + 2.4),
                xytext=(2.18, 73.5), fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    ax.set_xticks(xt)
    ax.set_xticklabels([t[0] for t in tracks], fontsize=8.8)
    ax.set_ylabel("4-Order Logit-Sum Accuracy lsum (%)")
    ax.set_title("C. Qwen3.5-9B Across Video-MME Tracks")
    ax.set_ylim(54, 88)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    save(fig, "fig10_videomme_9b_2b")


if __name__ == "__main__":
    main()
