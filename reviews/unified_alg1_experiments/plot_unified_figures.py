#!/usr/bin/env python3
"""
Generate 3 separate publication-grade figures for the unified Algorithm 1 experiment suite:
  1. fig_e1_dispatch.pdf / .png
  2. fig_e2_unknown_rank.pdf / .png
  3. fig_e3_pomdp_combolock.pdf / .png
"""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

OUT_DIR = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"


def plot_e1():
    d = json.loads((OUT_DIR / "results_e1.json").read_text(encoding="utf-8"))
    e1a = d["E1A_exact_mechanism"]
    e1b_red = d["E1B_learning"]["reduced_budget"]
    e1b_th = d["E1B_learning"]["theorem_budget"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): E1-A Stage-2 Analytical Diagnostic Separation (prescribed roll-in policy)
    labels = [
        r"Prescribed roll-in $\pi$ (TV)",
        r"Dual branch $D_2^u$ (TV)",
        r"Dual branch $D_2^w$ (TV)",
        r"3-part $\rho_{\mathrm{old}}$ (Stage-2 lb.)",
        r"Dual-only $\rho'$ (Stage-2 lb.)",
        r"Cut-2 $h^2$ Uniform",
        r"Cut-2 $h^2$ Weighted",
    ]
    vals = [
        e1a["tv_pi"],
        e1a["tv_D2u"],
        e1a["tv_D2w"],
        e1a["tv_rho_old"],
        e1a["tv_rho_new_2Bprime"],
        e1a["h2_cut2_only_uniform"],
        e1a["h2_cut2_only_weighted"],
    ]
    colors = [C_ORANGE, C_BLUE, C_SKY, C_GRAY, C_BLUE, C_GRAY, C_GREEN]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=colors, edgecolor="black", linewidth=0.6, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Stage-2 Analytical Distance (Clarabel SOCP)")
    ax1.set_title("(a) E1-A: Stage-2 Diagnostic Separation")
    ax1.set_xlim(0, 0.65)
    ax1.grid(axis="y", visible=False)
    for bar, v in zip(bars, vals):
        txt = f"{v:.4f}" if v > 0 else "0.0000 (blind)"
        ax1.text(v + 0.012, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=8.4, color="#222222")
    ax1.text(
        0.97, 0.05,
        f"Clarabel SOCP residuals:\n"
        f"dual gap = {e1a['socp_dual_gap']:.1e}\n"
        f"primal res = {e1a['socp_primal_res']:.1e}\n"
        f"hist res = {e1a['socp_hist_res']:.1e}",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BBBBBB", lw=0.8),
    )

    # Panel (b): E1-B Full Learning Curves
    styles = [
        ("Full Alg. 1 (2A+2B')", "Full Alg. 1", C_BLUE, "-", "o", 2.2),
        ("Planning-only", "Planning-only", C_ORANGE, "--", "s", 2.1),
        ("q-only bonus", "q-only bonus", C_SKY, "-.", "^", 1.8),
        ("No nested cuts", "No nested cuts", C_PURPLE, ":", "D", 1.9),
        ("Uniform Random + MLE", "Uniform Random + MLE", C_GREEN, "--", "v", 1.7),
    ]
    for json_key, disp_name, col, ls, mk, lw in styles:
        r = e1b_red[json_key]
        ep = np.asarray(r["episodes"], dtype=float)
        mu = np.asarray(r["tv_mean"], dtype=float)
        se = np.asarray(r["tv_se"], dtype=float)
        ax2.plot(ep, mu, label=f"{disp_name} ({r['final_tv_mean']:.3f})",
                 color=col, linestyle=ls, marker=mk, markersize=4.4, linewidth=lw)
        ax2.fill_between(ep, np.maximum(0, mu - se), mu + se, color=col, alpha=0.14)

    ax2.set_xlabel("Total Episodes")
    ax2.set_ylabel(r"Exact $\sup_\pi \mathrm{TV}(P_\star^\pi, P_{\hat\theta}^\pi)$")
    ax2.set_title("(b) E1-B: Learning from Empty Dataset (250 runs)")
    ax2.set_ylim(-0.015, 0.47)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)
    ax2.text(
        0.97, 0.54,
        f"Theorem-budget Alg. 1 ($T=1.38\\times 10^{{11}}$):\n"
        f"stop = {100*e1b_th['stop_rate']:.0f}%, MLE = {e1b_th['mle_calls_mean']:.2f},\n"
        f"TV = {e1b_th['final_tv_mean']:.4f} (max {e1b_th['final_tv_max']:.4f})",
        transform=ax2.transAxes, ha="right", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF6FC", edgecolor=C_BLUE, lw=0.8),
    )

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig_e1_dispatch.pdf")
    fig.savefig(OUT_DIR / "fig_e1_dispatch.png")
    plt.close(fig)
    print("Saved fig_e1_dispatch.pdf / .png")


def plot_e2():
    d = json.loads((OUT_DIR / "results_e2.json").read_text(encoding="utf-8"))
    e2a = d["E2A_rank_sweep"]
    e2b = d["E2B_eps_sweep"]
    emp = d["E2B_empirical_first_hit"]

    # Compact width so scaled-to-textwidth fonts stay large and legible in 1-col appendix
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.8))

    # Panel (a): E2-A Oracle Calls vs Unknown True Rank r (Fixed D=12, |Theta|=150)
    ranks = [2, 3, 4, 6, 12]
    for label, disp, col, ls, mk in [
        ("Frequent-Refit (Ablation)", "Frequent-Refit", C_ORANGE, "--", "s"),
        ("Reduced-budget Alg. 1", "Reduced-budget Alg. 1", C_BLUE, "-", "o"),
        ("Theorem-budget Alg. 1", "Theorem-budget Alg. 1", C_GREEN, "-.", "^"),
    ]:
        mu = [e2a[str(r)][label]["mle_calls_mean"] for r in ranks]
        se = [e2a[str(r)][label]["mle_calls_se"] for r in ranks]
        ax1.errorbar(ranks, mu, yerr=se, label=disp, color=col, linestyle=ls,
                     marker=mk, markersize=5.5, linewidth=2.1, capsize=3)

    ax1.set_xticks(ranks)
    ax1.set_xlabel(r"True Hidden Rank $r$ ($D=12,\ |\Theta|=150$)")
    ax1.set_ylabel("MLE & Planning Calls")
    ax1.set_title(r"(a) E2-A: Rank Adaptivity ($\varepsilon=0.4$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.6)
    ax1.text(
        0.97, 0.42,
        "All Alg. 1 & Freq.-Refit:\n100% stopped, TV = 0.0000\n(max TV = 0.0000)",
        transform=ax1.transAxes, ha="right", va="center", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EEF6FC", edgecolor=C_BLUE, lw=0.8),
    )

    # Panel (b): E2-B Episodes vs 1/eps (log-log)
    eps_list = [0.8, 0.4, 0.2, 0.1, 0.05]
    inv_eps = np.array([1.0 / e for e in eps_list])

    th_ep = np.array([e2b[str(e)]["Theorem-budget Alg. 1"]["episodes_mean"] for e in eps_list])
    rd_ep = np.array([e2b[str(e)]["Reduced-budget Alg. 1"]["episodes_mean"] for e in eps_list])
    em_ep = np.array([emp[str(e)]["restricted_mean_episodes"] for e in eps_list])

    ax2.loglog(inv_eps, th_ep, "o-", color=C_GREEN, linewidth=2.1, markersize=5.2,
               label="Theorem-budget Alg. 1")
    ax2.loglog(inv_eps, rd_ep, "s-", color=C_BLUE, linewidth=2.1, markersize=5.2,
               label="Reduced-budget Alg. 1")
    ax2.loglog(inv_eps, em_ep, "^--", color=C_PURPLE, linewidth=1.9, markersize=5.2,
               label=r"First-Hit ($\mathrm{TV}\leq \varepsilon/4$)")

    ref_x = np.array([1.5, 18.0])
    ref_y = 600.0 * (ref_x ** 2)
    ax2.loglog(ref_x, ref_y, ":", color=C_GRAY, linewidth=1.5, label=r"Ref. $\propto \varepsilon^{-2}$")

    ax2.set_xticks(inv_eps)
    ax2.set_xticklabels([f"{1/e:.2g}" for e in eps_list])
    ax2.set_xlabel(r"Inverse Accuracy $1/\varepsilon$ ($r=4, D=12$)")
    ax2.set_ylabel("Total Episodes (log scale)")
    ax2.set_title("(b) E2-B: Episode Scaling")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.58), frameon=True, framealpha=0.92, fontsize=8.2)

    # Panel (c): E2-B Oracle Calls vs 1/eps
    th_mle = np.array([e2b[str(e)]["Theorem-budget Alg. 1"]["mle_calls_mean"] for e in eps_list])
    th_mle_se = np.array([e2b[str(e)]["Theorem-budget Alg. 1"]["mle_calls_se"] for e in eps_list])
    rd_mle = np.array([e2b[str(e)]["Reduced-budget Alg. 1"]["mle_calls_mean"] for e in eps_list])
    rd_mle_se = np.array([e2b[str(e)]["Reduced-budget Alg. 1"]["mle_calls_se"] for e in eps_list])

    ax3.errorbar(inv_eps, rd_mle, yerr=rd_mle_se, fmt="s-", color=C_BLUE, linewidth=2.1,
                 markersize=5.2, capsize=3, label="Reduced-budget Alg. 1")
    ax3.errorbar(inv_eps, th_mle, yerr=th_mle_se, fmt="o-", color=C_GREEN, linewidth=2.1,
                 markersize=5.2, capsize=3, label="Theorem-budget Alg. 1")
    ax3.set_xscale("log")
    ax3.set_xticks(inv_eps)
    ax3.set_xticklabels([f"{1/e:.2g}" for e in eps_list])
    ax3.set_ylim(0, max(rd_mle.max(), 16) * 1.36)
    ax3.set_xlabel(r"Inverse Accuracy $1/\varepsilon$ ($16\times$ span)")
    ax3.set_ylabel("MLE & Planning Calls")
    ax3.set_title(r"(c) E2-B: Oracle Calls vs $1/\varepsilon$")
    ax3.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=8.5)
    ax3.text(
        0.04, 0.95,
        "Theorem-budget: 100% certified\n"
        "Reduced-budget: 100% empirical pass\n"
        + r"($\mathrm{TV} = 0 \leq \varepsilon/4$ at all $\varepsilon$)",
        transform=ax3.transAxes, ha="left", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EEF6FC", edgecolor=C_BLUE, lw=0.8),
    )

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig_e2_unknown_rank.pdf")
    fig.savefig(OUT_DIR / "fig_e2_unknown_rank.png")
    plt.close(fig)
    print("Saved fig_e2_unknown_rank.pdf / .png")


def plot_e3():
    d = json.loads((OUT_DIR / "results_e3.json").read_text(encoding="utf-8"))
    e3a = d["E3A_horizon_stress"]
    curves = d["E3B_factorial_curves_H6"]

    # Compact width so scaled-to-textwidth fonts stay large and legible in 1-col appendix
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.9))

    hs = [4, 6, 8]
    x = np.arange(len(hs))
    w = 0.20
    methods = [
        ("Full Alg. 1 (2A+2B')", "Full Alg. 1", C_BLUE),
        ("No nested cuts", "No nested cuts", C_GREEN),
        ("Random + Forced Insp.", "Random + Forced Insp.", C_GOLD),
        ("Uniform Random + MLE", "Uniform Random + MLE", C_ORANGE),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    # Panel (a): Worst-case trajectory TV vs H
    for (json_key, disp_name, col), off in zip(methods, offsets):
        mu = [e3a[str(h)][json_key]["tv_mean"] for h in hs]
        se = [e3a[str(h)][json_key]["tv_se"] for h in hs]
        ax1.bar(x + off, mu, width=w, yerr=se, capsize=2.2,
                color=col, edgecolor="black", lw=0.55, label=disp_name)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"H={h}\n(T={e3a[str(h)]['_meta']['T_total']})" for h in hs])
    ax1.set_ylabel(r"Exact $\sup_\pi \mathrm{TV}(P_\star^\pi, P_{\hat\theta}^\pi)$ ($\downarrow$)")
    ax1.set_title("(a) E3-A: Worst-Case TV vs $H$")
    ax1.set_ylim(0, max(e3a["8"]["Uniform Random + MLE"]["tv_mean"] * 1.46, 0.135))
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel (b): Valid terminal inspection frequency (%) vs H
    for (json_key, disp_name, col), off in zip(methods, offsets):
        rates = [100.0 * e3a[str(h)][json_key]["valid_inspect_rate"] for h in hs]
        se_r = [100.0 * e3a[str(h)][json_key]["valid_inspects_se"] / e3a[str(h)]["_meta"]["T_total"] for h in hs]
        ax2.bar(x + off, rates, width=w, yerr=se_r, capsize=2.2,
                color=col, edgecolor="black", lw=0.55, label=disp_name)
    ana_rates = [100.0 * e3a[str(h)]["_meta"]["analytical_random_valid_insp_prob"] for h in hs]
    ax2.plot(x + 1.5 * w, ana_rates, "kD--", markersize=4.5, lw=1.25,
             label=r"Theory $\frac{1}{2}(0.475)^{H-2}$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"H={h}\n(T={e3a[str(h)]['_meta']['T_total']})" for h in hs])
    ax2.set_ylabel(r"Valid Inspection Rate (%) ($\uparrow$)")
    ax2.set_title("(b) E3-A: Deep Inspection Rate")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.1)

    # Panel (c): Cut x Mixture 2x2 Factorial TV Learning Curves (H=6, zoomed 0..300)
    curve_styles = [
        ("Uniform + rho_old (Baseline)", r"Uniform + 3-part $\rho_{\mathrm{old}}$", C_GRAY, "--", "s", 1.9),
        ("Weighted + rho_old (2A only)", r"Weighted + 3-part $\rho_{\mathrm{old}}$", C_GREEN, "-", "o", 2.1),
        ("Uniform + rho_new (2B' only)", r"Uniform + Dual-only $\rho'$", C_ORANGE, "-.", "^", 1.9),
        ("Weighted + rho_new (2A + 2B')", r"Weighted + Dual-only $\rho'$", C_BLUE, "-", "D", 2.1),
    ]
    for json_key, disp_name, col, ls, mk, lw in curve_styles:
        c = curves[json_key]
        ep = np.asarray(c["episodes"], dtype=float)
        mu = np.asarray(c["tv_mean"], dtype=float)
        se = np.asarray(c["tv_se"], dtype=float)
        mask = ep <= 300.0
        ax3.plot(ep[mask], mu[mask], label=disp_name, color=col, linestyle=ls, marker=mk,
                 markersize=4.5, linewidth=lw)
        ax3.fill_between(ep[mask], np.maximum(0.0, mu[mask] - se[mask]), mu[mask] + se[mask],
                         color=col, alpha=0.13)
    ax3.set_xlim(0, 310)
    ax3.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax3.set_xlabel("Total Episodes $T$ (all 0 at $T=450$)")
    ax3.set_ylabel(r"Exact $\sup_\pi \mathrm{TV}(P_\star^\pi, P_{\hat\theta}^\pi)$ ($\downarrow$)")
    ax3.set_title(r"(c) E3-B: Cut & Mixture ($H=6$)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig_e3_pomdp_combolock.pdf")
    fig.savefig(OUT_DIR / "fig_e3_pomdp_combolock.png")
    plt.close(fig)
    print("Saved fig_e3_pomdp_combolock.pdf / .png")


if __name__ == "__main__":
    plot_e1()
    plot_e2()
    plot_e3()
