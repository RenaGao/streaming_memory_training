#!/usr/bin/env python3
"""Generate publication-grade Cross-Scale (Fig 8) and Cross-Architecture (Fig 9) figures.

Reads:
  - docs/reports/data/summary_q9b_103.json
  - docs/reports/data/summary_q2b_103.json
  - docs/reports/data/summary_gemma4_103.json
Writes:
  - docs/reports/figures/fig8_cross_scale_2b_vs_9b.{png,pdf}
  - docs/reports/figures/fig9_gemma4_cross_arch.{png,pdf}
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
    "legend.fontsize": 8.4,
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

REPORT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(REPORT_DIR, "data")
FIG_DIR = os.path.join(REPORT_DIR, "figures")


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] saved {name}.png")


def plot_fig8_cross_scale(M9, M2, MG):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))

    # --- Panel A: Cross-Scale 8K Delta over Later-Use Base (c4 & lsum) ---
    ax = axes[0]
    pairs = [
        ("sall",      "q2b_sall_8k",                 "q9b_sall_8k"),
        ("base\nnv=0","q2b_base_nv0_8k",             "q9b_base_nv0_8k"),
        ("vs_s8",     "q2b_vs_s8_8k",                "q9b_vs_s8_8k"),
        ("vs+||V||",  "q2b_vnorm_only_8k",           "q9b_vnorm_only_8k"),
        ("gvn\nsn05", "q2b_gvn_sn05_8k",             "q9b_gvn_sn05_8k"),
        ("delim\nsall","q2b_rc_delim_sall_8k",       "rc_delim_sall_8k"),
        ("asym\nL3",  "q2b_rc_asym_l3_8k",           "rc_asym_l3_8k"),
        ("delim+\nskel15", "q2b_rc_delim_asym_skel15_8k", "rc_delim_asym_skel15_8k"),
    ]
    x = np.arange(len(pairs))
    w = 0.27
    d2_c4 = [M2[k2]["delta_vs_same_budget"]["c4"]["delta_pp"] for _, k2, _ in pairs]
    d2_lo = [M2[k2]["delta_vs_same_budget"]["c4"]["delta_pp"] - M2[k2]["delta_vs_same_budget"]["c4"]["ci95"][0] for _, k2, _ in pairs]
    d2_hi = [M2[k2]["delta_vs_same_budget"]["c4"]["ci95"][1] - M2[k2]["delta_vs_same_budget"]["c4"]["delta_pp"] for _, k2, _ in pairs]
    d9_c4 = [M9[k9]["c4_pct"] - M9["q9b_base_8k"]["c4_pct"] for _, _, k9 in pairs]
    d9_ls = [M9[k9]["lsum_pct"] - M9["q9b_base_8k"]["lsum_pct"] for _, _, k9 in pairs]

    b1 = ax.bar(x - w, d2_c4, width=w, color=C_BLUE, alpha=0.90, edgecolor="#1F2937", linewidth=0.5,
                yerr=[d2_lo, d2_hi], capsize=2.2, error_kw=dict(ecolor="#1E3A8A", lw=0.9), label="2B Δ4-cyc (95% CI)")
    b2 = ax.bar(x, d9_c4, width=w, color=C_ORANGE, alpha=0.88, edgecolor="#1F2937", linewidth=0.5, label="9B Δ4-cyc")
    b3 = ax.bar(x + w, d9_ls, width=w, color=C_TEAL, alpha=0.85, edgecolor="#1F2937", linewidth=0.5, label="9B Δlsum")

    ax.axhline(0, color="#374151", linewidth=0.9)
    for b, v in zip(b1, d2_c4):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15 + (1.35 if v > 4 else 1.1),
                f"+{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E3A8A")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.0)
    ax.set_ylabel("Gain over 8K Later-Use Base (pp)")
    ax.set_title("A. Cross-Scale 8K Gains (Full 103 Videos)")
    ax.set_ylim(-0.3, 7.3)
    ax.legend(loc="upper left", fontsize=8.0, ncol=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel B: Option-A Prediction Rate (A%) Calibration Across Models ---
    ax = axes[1]
    stages = [
        ("Later-Use\nbase", "q2b_base_8k", "q9b_base_8k"),
        ("sall",            "q2b_sall_8k", "q9b_sall_8k"),
        ("delim\nsall",     "q2b_rc_delim_sall_8k", "rc_delim_sall_8k"),
        ("vs_s8",           "q2b_vs_s8_8k", "q9b_vs_s8_8k"),
        ("gvn\nsn05",       "q2b_gvn_sn05_8k", "q9b_gvn_sn05_8k"),
        ("asym\nL3",        "q2b_rc_asym_l3_8k", "rc_asym_l3_8k"),
    ]
    xs = np.arange(len(stages))
    a2 = [M2[k2]["A_pct"] for _, k2, _ in stages]
    a9 = [M9[k9]["a0_pct"] for _, _, k9 in stages]
    ag = MG["ours"]["A_pct"]

    ax.plot(xs, a2, marker="o", linewidth=2.2, markersize=6.5, color=C_BLUE, label=f"Qwen3.5-2B ({a2[0]:.1f}% to {a2[-1]:.1f}%)")
    ax.plot(xs, a9, marker="s", linewidth=2.2, markersize=6.0, color=C_ORANGE, label=f"Qwen3.5-9B ({a9[0]:.1f}% to {max(a9):.1f}%)")
    ax.axhline(ag, color=C_PURPLE, linestyle="-.", linewidth=1.6, label=f"Gemma 4 E4B ours ({ag:.1f}%)")
    ax.axhline(25.0, color=C_GREEN, linestyle="--", linewidth=1.2, alpha=0.85, label="Uniform ideal (25.0%)")

    for xi, v in zip(xs, a2):
        ax.text(xi, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    for xi, v in zip(xs, a9):
        ax.text(xi, v - 2.6, f"{v:.1f}%", ha="center", va="top", fontsize=7.6, color="#B45309")

    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.3)
    ax.set_ylabel("Option-A Prediction Rate A% (o0)")
    ax.set_title("B. Option-A Bias Collapse & Debiasing")
    ax.set_ylim(12, 58)
    ax.legend(loc="upper right", fontsize=7.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Qwen3.5-2B Budget Scaling (2K / 4K / 8K) ---
    ax = axes[2]
    budgets = [2, 4, 8]
    bx = np.array([0, 1, 2])
    series = [
        ("Later-Use base",         ["q2b_base_2k", "q2b_base_4k", "q2b_base_8k"],                         C_ORANGE, "o", "--"),
        ("vs_s8 (nv=0)",           ["q2b_vs_s8_2k", "q2b_vs_s8_4k", "q2b_vs_s8_8k"],                       C_BLUE,   "s", "-"),
        ("rc_delim_sall (+||V||)", ["q2b_rc_delim_sall_2k", "q2b_rc_delim_sall_4k", "q2b_rc_delim_sall_8k"], C_INDIGO, "^", "-"),
        ("rc_delim_asym_skel15",   ["q2b_rc_delim_asym_skel15_2k", "q2b_rc_delim_asym_skel15_4k", "q2b_rc_delim_asym_skel15_8k"], C_PURPLE, "D", "-"),
    ]
    for lab, ks, col, mk, ls in series:
        ys = [M2[k]["c4"] for k in ks]
        ax.plot(bx, ys, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, color=col, label=lab)
    # Also mark 8K rc_asym_l3 peak!
    y_asym = M2["q2b_rc_asym_l3_8k"]["c4"]
    ax.scatter([2], [y_asym], marker="*", s=150, color=C_RED, zorder=6, label=f"rc_asym_l3 8K ({y_asym:.2f}%)")

    b8 = M2["q2b_base_8k"]["c4"]
    ax.axhline(b8, color=C_ORANGE, linestyle=":", linewidth=1.2, alpha=0.85)
    ax.text(1.52, b8 + 0.16, f"8K base = {b8:.2f}%", fontsize=7.9, color="#B45309", fontweight="bold", ha="center")

    # Annotate key points cleanly in open whitespace
    ax.annotate(f"47.77%\n(+2.24 vs 8K base)", xy=(1, M2["q2b_rc_delim_sall_4k"]["c4"]),
                xytext=(0.82, 49.55), fontsize=7.6, fontweight="bold", color=C_INDIGO, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_INDIGO, lw=0.9))
    ax.annotate(f"45.29%\n(~8K base at 1/4 KV)", xy=(0, M2["q2b_rc_delim_sall_2k"]["c4"]),
                xytext=(0.18, 47.45), fontsize=7.5, color=C_INDIGO, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_INDIGO, lw=0.85))
    ax.text(2.03, y_asym + 0.25, f"{y_asym:.2f}%", fontsize=8.0, fontweight="bold", color=C_RED, ha="right")

    ax.set_xticks(bx)
    ax.set_xticklabels(["2K", "4K", "8K"], fontsize=9.5)
    ax.set_xlabel("KV Budget M (tokens)")
    ax.set_ylabel("4-Cyclic Accuracy (%)")
    ax.set_title("C. Qwen3.5-2B Budget Scaling (1,549 Q)")
    ax.set_ylim(42.3, 51.8)
    ax.legend(loc="lower right", fontsize=7.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    save(fig, "fig8_cross_scale_2b_vs_9b")


def plot_fig9_gemma4(SG):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    M = SG["methods"]
    AN = SG["store_anatomy_103"]
    D5 = SG["diag5_vnorm"]

    # --- Panel A: Per-Layer Store Composition on Gemma 4 E4B (Full-103 Mean, vanilla ours) ---
    ax = axes[0]
    layers = ["5", "11", "17", "23"]
    lx = np.arange(len(layers))
    w = 0.56
    vid = np.array([AN["ours"]["layers"][L]["vid_pct"] for L in layers])
    ts  = np.array([AN["ours"]["layers"][L]["ts_pct"] for L in layers])
    eoi = np.array([AN["ours"]["layers"][L]["eoi_pct"] for L in layers])
    boi = np.array([AN["ours"]["layers"][L]["boi_pct"] for L in layers])

    ax.bar(lx, vid, width=w, color=C_BLUE, alpha=0.88, edgecolor="white", linewidth=0.6, label="Visual (VID)")
    ax.bar(lx, ts,  width=w, bottom=vid, color=C_ORANGE, alpha=0.88, edgecolor="white", linewidth=0.6, label="Timestamp (MM:SS)")
    ax.bar(lx, eoi, width=w, bottom=vid+ts, color=C_RED, alpha=0.88, edgecolor="white", linewidth=0.6, label="EOI (<image|>)")
    ax.bar(lx, boi, width=w, bottom=vid+ts+eoi, color=C_PURPLE, alpha=0.88, edgecolor="white", linewidth=0.6, label="BOI (<|image>)")

    for i in range(len(layers)):
        ax.text(lx[i], vid[i] / 2, f"{vid[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        if ts[i] >= 9:
            ax.text(lx[i], vid[i] + ts[i] / 2, f"{ts[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if eoi[i] >= 8:
            ax.text(lx[i], vid[i] + ts[i] + eoi[i] / 2, f"{eoi[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")

    ax.set_xticks(lx)
    ax.set_xticklabels(["L5\n(early)", "L11\n(mid)", "L17\n(visual peak)", "L23\n(readout-shared)"], fontsize=8.8)
    ax.set_ylabel("Retained Store Composition (%)")
    ax.set_title("A. Gemma 4 E4B Store Anatomy (103 Videos)")
    ax.set_ylim(0, 114)
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel B: Constant ||V||_2 (V-RMSNorm) & Cross-Layer Union Diversity ---
    ax = axes[1]
    # Show per-layer ||V||_2 across token types from 5-video diagnostic (exact constant 22.63!)
    # PLUS right y-axis showing union_vis_pct across rules!
    # Actually cleaner: single metric panel showing cross-layer visual union (%) across the 5 rules + V-RMSNorm callout!
    rules_b = [
        ("ours\n(vanilla)",     "ours",                 C_GREEN),
        ("rc_delim\n(no B/E)",  "rc_delim",             C_BLUE),
        ("rc_nonvis0\n(no TS)", "rc_nonvis0",           C_RED),
        ("rc_asym\n(L23<-L17)",  "rc_asym_l23",          C_ORANGE),
        ("delim+asym\n+skel15", "rc_delim_asym_skel15", C_PURPLE),
    ]
    xb = np.arange(len(rules_b))
    u_vis = [AN[k]["union_vis_pct_mean"] for _, k, _ in rules_b]
    u_fr  = [AN[k]["union_fr_pct_mean"] for _, k, _ in rules_b]
    cols_b = [c for _, _, c in rules_b]

    bars = ax.bar(xb, u_fr, width=0.52, color=cols_b, alpha=0.86, edgecolor="#1F2937", linewidth=0.5)
    for b, fr, vp in zip(bars, u_fr, u_vis):
        ax.text(b.get_x() + b.get_width() / 2, fr + 1.0, f"{fr:.1f}%\n({vp:.1f}% vis)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Clean mechanistic callout box showing V-RMSNorm measurement from diag5
    v_vid = np.mean([v["layers"]["23"]["vn_vid"] for v in D5])
    v_eoi = np.mean([v["layers"]["23"]["vn_eoi"] for v in D5])
    v_ts  = np.mean([v["layers"]["23"]["vn_ts"]  for v in D5])
    box_txt = (
        f"V-RMSNorm Exact Invariance (diag5):\n"
        f"||V||2(VID) = {v_vid:.2f}  |  ||V||2(EOI) = {v_eoi:.2f}\n"
        f"||V||2(TS)  = {v_ts:.2f}  (= sqrt(512) identically)\n"
        f"=> Value-norm rescoring is inert;\n"
        f"   L23 <- L17 collapses union diversity"
    )
    ax.text(0.50, 0.04, box_txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.7,
            bbox=dict(boxstyle="round,pad=0.48", facecolor="white", edgecolor="#94A3B8", linewidth=0.95, alpha=0.96))

    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in rules_b], fontsize=8.1)
    ax.set_ylabel("4-Layer Frame Coverage Union (%)")
    ax.set_title("B. V-RMSNorm & Cross-Layer Union Diversity")
    ax.set_ylim(18, 92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Full-103 Paired Accuracy on Gemma 4 E4B (M=8,192) ---
    ax = axes[2]
    order_c = [
        ("Q",                    "Question\nonly",      C_LIGHT),
        ("rand",                 "Random\n(8K)",        C_GRAY),
        ("rc_nonvis0",           "rc_nonvis0\n(no TS)", C_RED),
        ("rc_delim",             "rc_delim\n(no B/E)",  C_BLUE),
        ("rc_delim_asym_skel15", "delim+asym\n+skel15", C_PURPLE),
        ("rc_asym_l23",          "rc_asym\nL23",        C_ORANGE),
        ("ours",                 "Later-Use\nours",     C_GREEN),
    ]
    xc = np.arange(len(order_c))
    wc = 0.37
    c4s = [M[k]["c4"] for k, _, _ in order_c]
    lss = [M[k]["lsum"] for k, _, _ in order_c]
    ccols = [c for _, _, c in order_c]

    bc1 = ax.bar(xc - wc/2, c4s, width=wc, color=ccols, alpha=0.90, edgecolor="#1F2937", linewidth=0.5, label="4-cyclic")
    bc2 = ax.bar(xc + wc/2, lss, width=wc, color=ccols, alpha=0.38, edgecolor=ccols, linewidth=1.1, hatch="//", label="lsum")
    ax.axhline(M["ours"]["c4"], color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75)

    for i, (k, v4, vl) in enumerate(zip([o[0] for o in order_c], c4s, lss)):
        d = M[k]["delta_vs_ours"]["c4"]["delta_pp"]
        top_y = max(v4, vl) + 0.75
        if k in ("Q", "rand", "ours"):
            lbl = f"{v4:.1f}%"
            col_t = C_GREEN if k == "ours" else "#111827"
            fw = "bold" if k == "ours" else "normal"
        else:
            lbl = f"{v4:.1f}%\n({d:+.1f})"
            col_t = C_RED if d < -1.2 else "#111827"
            fw = "bold" if d < -1.2 else "normal"
        ax.text(xc[i], top_y, lbl, ha="center", va="bottom", fontsize=7.2, fontweight=fw, color=col_t)

    ax.set_xticks(xc)
    ax.set_xticklabels([o[1] for o in order_c], fontsize=7.8)
    ax.set_ylabel("LVBench Accuracy (%)")
    ax.set_title("C. Full-103 Paired Accuracy (Gemma 4 E4B)")
    ax.set_ylim(18, 53.5)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    save(fig, "fig9_gemma4_cross_arch")


def main():
    M9 = json.load(open(f"{DATA_DIR}/summary_q9b_103.json"))["methods"]
    M2 = json.load(open(f"{DATA_DIR}/summary_q2b_103.json"))["methods"]
    SG = json.load(open(f"{DATA_DIR}/summary_gemma4_103.json"))
    plot_fig8_cross_scale(M9, M2, SG["methods"])
    plot_fig9_gemma4(SG)


if __name__ == "__main__":
    main()
