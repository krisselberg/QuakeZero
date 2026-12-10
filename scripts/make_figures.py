#!/usr/bin/env python3
"""Generate ALL publication figures (PDF + PNG) directly from results/benchmark_summary.json.

Produces:
  1. paper/fig_hero_quakezero.{pdf,png}        (Hero Figure 1 + README banner: Arch, 8-Region Gains, 0-100% CSEP Mean + All-4)
  2. paper/fig_opcurve_and_decomp.{pdf,png}    (Figure 2: 1h-72h Trajectory with 95% CIs + Marginal Component Decomposition incl. Branching TPP)
  3. paper/fig_atlas_and_csep_subtests.{pdf,png} (Figure 3: Physical Atlas + CSEP Sub-Test & All-4 Diagnostic)
  4. paper/fig_boundary_and_ablations.{pdf,png}  (Figure 4: Volcanic Boundary + Null Control, Oracle, & Tip Ablation)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from quakezero.etas_core import unpack_theta_np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
PAPER_DIR = REPO_ROOT / "paper"

SHORT_REG = {
    "Alaska_USGS": "Alaska",
    "Chile_EMSC": "Chile†",
    "Italy_INGV": "Italy",
    "Japan_USGS": "Japan†",
    "NZ_GeoNet": "New Zealand",
    "NorCal": "NorCal",
    "SoCal": "SoCal",
    "Turkey_Aegean_EMSC": "Turkey/Aegean†",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_figure_1(rep: dict) -> None:
    """Hero Figure 1: Architecture Schematic + 8-Region LORO Gains + 0-100% CSEP (Mean & All-4)."""
    _setup_style()
    fig = plt.figure(figsize=(15.8, 4.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.25, 1.38], wspace=0.31)

    # Panel A: Architecture schematic
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("A. QuakeZero: Frozen Amortized ETAS+STAI", fontweight="bold", pad=10)

    e2e = rep["latency"]["end_to_end_same_host"]
    lat_6h = e2e["SoCal_6h"]["quakezero"]["end_to_end_ms"]["median"]
    lat_kai = e2e["Kaikoura_24h"]["quakezero"]["end_to_end_ms"]["median"]
    lat_mlp_lo = e2e["SoCal_6h"]["quakezero"]["mlp_only_ms"]["median"]
    lat_mlp_hi = e2e["Kaikoura_24h"]["quakezero"]["mlp_only_ms"]["median"]
    n_params = rep["provenance"]["benchmark_meta"]["quakezero_params"]

    def box(x, y, w, h, title, body, fc, ec):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.35", fc=fc, ec=ec, lw=1.4)
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h - 0.35, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color="#1a1a1a")
        ax0.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=7.5, color="#2c2c2c", linespacing=1.28)

    box(
        0.3, 7.2, 9.4, 2.3,
        "1. Early Causal Catalog ($t < t_{\\mathrm{ctx}}$)",
        "61 scale-free early decay & censoring stats\n+ 12-dim global-prior score gradient\n(Zero region IDs, zero raw lat/lon)",
        "#eef4fb", "#2b5c8f",
    )
    box(
        0.3, 3.9, 9.4, 2.35,
        f"2. Frozen Posterior Net ({n_params:,} params)",
        f"{lat_6h:.1f}–{lat_kai:.1f} ms e2e ({lat_mlp_lo:.2f}–{lat_mlp_hi:.2f} ms MLP, 1-thr CPU)\nOutputs diagonal $\\mathcal{{N}}(\\mu(x), \\mathrm{{diag}}(\\sigma(x)^2))$\nover 12 physical ETAS+STAI parameters",
        "#fdf3e7", "#d95f02",
    )
    box(
        0.3, 0.4, 9.4, 2.55,
        "3. Closed-Form ETAS+STAI Physics",
        "32-pole Omori–Utsu + heavy-tailed spatial kernel\n+ piecewise-exp closed-loop STAI\nQuadrature parity $< 1.2\\times 10^{-5}$; 0 clamped params",
        "#edf7ee", "#2e7d32",
    )

    ax0.annotate("", xy=(5.0, 6.42), xytext=(5.0, 7.12), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#444444"))
    ax0.annotate("", xy=(5.0, 3.12), xytext=(5.0, 3.82), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#444444"))

    # Panel B: 8-Region Disjoint Out-of-Region LORO Gains (vs converged EB11_emp and Global Marg.)
    ax1 = fig.add_subplot(gs[0, 1])
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    c2 = rep["comparisons"]["H2_24h_7d"]["C1b_QuakeZero"]
    regions = sorted(c1["vs_EB11_emp"]["per_region"].keys())
    y = np.arange(len(regions))
    hw = 0.20

    h1_eb11 = [c1["vs_EB11_emp"]["per_region"][r]["dLL"] for r in regions]
    h2_eb11 = [c2["vs_EB11_emp"]["per_region"][r]["dLL"] for r in regions]
    h1_bm = [c1["vs_B0_Marginalized"]["per_region"][r]["dLL"] for r in regions]
    h2_bm = [c2["vs_B0_Marginalized"]["per_region"][r]["dLL"] for r in regions]

    ax1.barh(y + 1.5 * hw, h1_eb11, height=hw, color="#1b6ca8", label="6–72 h vs. Conv. EB 11p")
    ax1.barh(y + 0.5 * hw, h2_eb11, height=hw, color="#74add1", label="24 h–7 d vs. Conv. EB 11p")
    ax1.barh(y - 0.5 * hw, h1_bm, height=hw, color="#d95f02", label="6–72 h vs. Global Marg.")
    ax1.barh(y - 1.5 * hw, h2_bm, height=hw, color="#fdae6b", label="24 h–7 d vs. Global Marg.")
    ax1.axvline(0.0, color="black", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_REG[r] for r in regions], fontsize=8.4)
    ax1.set_xlabel("Out-of-Region Gain (nats / event)", fontweight="bold")
    ax1.set_title("B. Out-of-Region LORO Gains († = Fresh-3)", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=7.2)
    ax1.grid(axis="x", alpha=0.25)

    # Panel C: 0-100% y-axis, all bars from the identical paired POST-HOC 1,000-sim suite
    ax2 = fig.add_subplot(gs[0, 2])
    cs1 = rep["csep_paired_summary"]["H1_6h_72h"]["grid_12"]
    cs2 = rep["csep_paired_summary"]["H2_24h_7d"]["grid_12"]
    bars_spec = [
        ("B1d_Laplace_STAI", "EB 8p\n(Laplace)"),
        ("EB11_emp_Conv", "EB11\nConv."),
        ("EB11_MAP_QZSigma", "EB11\nMAP+QZ$\\sigma$"),
        ("EB11_emp_Conv_Subcrit", "EB11\nSubcr."),
        ("NeuralTPP_Branching", "Branch.\nTPP"),
        ("B0_Marginalized", "Glob.\nMarg."),
        ("C1b_QuakeZero_5SeedMixture", "QuakeZero\n(5-Mix)"),
    ]
    x = np.arange(len(bars_spec))
    w = 0.37
    m1 = [cs1[k]["combined_4test"] * 100.0 for k, _ in bars_spec]
    m2 = [cs2[k]["combined_4test"] * 100.0 for k, _ in bars_spec]
    a1 = [cs1[k]["all4_pass"] * 100.0 for k, _ in bars_spec]
    a2 = [cs2[k]["all4_pass"] * 100.0 for k, _ in bars_spec]

    # Full-height pale bars for Mean Sub-Test %, solid dark foreground bars for strict All-4-Pass %
    ax2.bar(x - w / 2 - 0.015, m1, width=w, color="#a6cee3", edgecolor="#1b6ca8", lw=0.9, label="H1 Mean Sub-Test %")
    ax2.bar(x + w / 2 + 0.015, m2, width=w, color="#fdcc8a", edgecolor="#d95f02", lw=0.9, label="H2 Mean Sub-Test %")
    ax2.bar(x - w / 2 - 0.015, a1, width=w, color="#1b6ca8", alpha=0.92, label="H1 All-4 Pass %")
    ax2.bar(x + w / 2 + 0.015, a2, width=w, color="#d95f02", alpha=0.92, label="H2 All-4 Pass %")

    for idx in range(len(bars_spec)):
        # Label All-4 inside/just below bar top in white, and Mean cleanly above bar top
        ax2.text(x[idx] - w / 2 - 0.015, a1[idx] - 3.0, f"{a1[idx]:.0f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")
        ax2.text(x[idx] + w / 2 + 0.015, a2[idx] - 3.0, f"{a2[idx]:.0f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")
        dy1, dy2 = 1.2, 1.2
        if abs(m1[idx] - m2[idx]) < 4.5:
            if m1[idx] >= m2[idx]:
                dy1, dy2 = 5.2, 1.0
            else:
                dy1, dy2 = 1.0, 5.2
        ax2.text(x[idx] - w / 2 - 0.015, m1[idx] + dy1, f"{m1[idx]:.1f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#1b6ca8")
        ax2.text(x[idx] + w / 2 + 0.015, m2[idx] + dy2, f"{m2[idx]:.1f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#b34700")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in bars_spec], fontsize=7.0)
    ax2.set_ylim(0.0, 108.0)
    ax2.set_ylabel("Zero-Drop CSEP Pass Rate (%)", fontweight="bold")
    ax2.set_title("C. 1,000-Sim CSEP: Mean (top) & All-4 (solid)", fontweight="bold", pad=10)
    ax2.legend(loc="lower left", ncol=2, fontsize=6.5, framealpha=0.94)
    ax2.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"fig_hero_quakezero.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figure_2(rep: dict) -> None:
    """Figure 2: Operational 1h-72h Trajectory (with QZ-EB11 95% CIs) + Marginal Component Decomposition."""
    _setup_style()
    fig = plt.figure(figsize=(14.4, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.04], wspace=0.26)
    gs_left = gs[0, 0].subgridspec(2, 1, height_ratios=[2.45, 1.0], hspace=0.09)
    ax_top = fig.add_subplot(gs_left[0, 0])
    ax_bot = fig.add_subplot(gs_left[1, 0], sharex=ax_top)

    op = rep["op_curve_summaries"]
    opc = rep["op_curve_comparisons"]
    hrs = [1, 3, 6, 12, 24, 72]
    lbls = ["1h", "3h", "6h", "12h", "24h", "72h"]
    ref = np.array([op[t]["B0_STAI"]["pooled_ll_per_ev"] for t in lbls])

    top_curves = [
        ("C1b_QuakeZero", "QuakeZero (5-seed, frozen)", "#1b6ca8", "o", "-", 2.3),
        ("NeuralTPP_Branching", "Branching Neural TPP (POST-HOC)", "#17becf", "s", "-.", 1.9),
        ("EB11_emp", "Online EB 11-param (POST-HOC conv.)", "#2e7d32", "P", "-", 1.9),
        ("B1_NoBetaUpdate", "Online EB 7-param (fixed $\\beta$)", "#d62728", "^", "--", 1.6),
        ("B1d_Laplace_STAI", "Online EB 8-param (Laplace)", "#9467bd", "v", "--", 1.4),
        ("B0_Marginalized", "Global Marginalized Prior", "#e67e22", "D", ":", 1.6),
        ("B0_STAI", "Global MLE (reference = 0)", "#555555", "x", ":", 1.0),
    ]
    for arm_k, name, col, mk, ls, lw in top_curves:
        vals = np.array([op[t][arm_k]["pooled_ll_per_ev"] for t in lbls]) - ref
        ax_top.plot(hrs, vals, marker=mk, linestyle=ls, color=col, lw=lw, ms=5.2, label=name)

    # Shaded 95% bootstrap CI of (QuakeZero - converged EB11_emp) anchored around converged EB11_emp curve
    eb_vals = np.array([op[t]["EB11_emp"]["pooled_ll_per_ev"] for t in lbls]) - ref
    ci_lo = np.array([opc[t]["vs_EB11_emp"]["pooled_ci95"][0] for t in lbls])
    ci_hi = np.array([opc[t]["vs_EB11_emp"]["pooled_ci95"][1] for t in lbls])
    ax_top.fill_between(hrs, eb_vals + ci_lo, eb_vals + ci_hi, color="#1b6ca8", alpha=0.14, label="95% CI: QZ $-$ EB11 conv.")

    nt_vals = np.array([op[t]["NeuralTPP_RECAST"]["pooled_ll_per_ev"] for t in lbls]) - ref
    ax_bot.plot(hrs, nt_vals, marker="s", linestyle="-.", color="#8c564b", lw=1.9, ms=5.2, label="Neural TPP (3-anchor spatial, 5-seed)")

    ax_top.set_xscale("log")
    ax_top.set_ylim(-0.04, 0.36)
    ax_bot.set_ylim(min(nt_vals) - 0.14, max(nt_vals) + 0.14)
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False, bottom=False)

    d = 0.014
    kw = dict(transform=ax_top.transAxes, color="k", clip_on=False, lw=1.0)
    ax_top.plot((-d, +d), (-d, +d), **kw)
    kw.update(transform=ax_bot.transAxes)
    ax_bot.plot((-d, +d), (1 - d * 2.2, 1 + d * 2.2), **kw)

    ax_bot.set_xticks(hrs)
    ax_bot.set_xticklabels(lbls)
    ax_bot.set_xlabel("Forecast Issue Time After Mainshock (Next 72 h Window)", fontweight="bold")
    ax_top.set_title("A. Operational Early-Hour Curve (shaded: 95% CI, QZ $-$ EB11 conv.)", fontweight="bold", pad=10)
    ax_top.legend(loc="lower right", ncol=2, fontsize=6.2, framealpha=0.95)
    ax_bot.legend(loc="upper right", fontsize=7.0, framealpha=0.95)
    ax_top.grid(True, which="both", alpha=0.25)
    ax_bot.grid(True, which="both", alpha=0.25)
    fig.text(0.065, 0.50, "Pooled Gain vs. Global MLE (nats / event)", va="center", rotation="vertical", fontweight="bold", fontsize=9.5)

    # Panel B: Marginal Component Decomposition (Time / Space / Mag) on H1 incl. Branching TPP
    ax2 = fig.add_subplot(gs[0, 1])
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    comps = [
        ("vs_B0_STAI", "vs. Glob.\nMLE"),
        ("vs_B0_Marginalized", "vs. Glob.\nMarg."),
        ("vs_B1_NoBetaUpdate", "vs. EB 7p\n(Fix-$\\beta$)"),
        ("vs_EB11_emp", "vs. EB11\n(Conv.)"),
        ("vs_NeuralTPP_Branching", "vs. Branch.\nTPP"),
        ("vs_NeuralTPP_RECAST", "vs. 3-Anc.\nTPP"),
    ]
    x = np.arange(len(comps))
    w = 0.25
    dt = [c1[k]["pooled_dTime"] for k, _ in comps]
    ds = [c1[k]["pooled_dSpace"] for k, _ in comps]
    dm = [c1[k]["pooled_dMag"] for k, _ in comps]
    ax2.bar(x - w, dt, width=w, color="#1b6ca8", label="Temporal LL")
    ax2.bar(x, ds, width=w, color="#d95f02", label="Spatial LL")
    ax2.bar(x + w, dm, width=w, color="#2e7d32", label="Magnitude LL")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in comps], fontsize=7.6)
    ax2.set_ylabel("Marginal Component Gain on 6–72 h (nats / ev)", fontweight="bold")
    ax2.set_title("B. Marginal Time / Space / Magnitude Gain (6–72 h)", fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"fig_opcurve_and_decomp.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figure_3(rep: dict) -> None:
    """Figure 3: Physical Posterior Atlas (K0 vs d0) + CSEP Sub-Test & All-4 Diagnostic (incl. SD<=0.66 & Branching TPP)."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.0, 1.24], "wspace": 0.28})

    ax = axes[0]
    regime_map = {
        "Japan_USGS": ("Subduction (Japan/Chile/Alaska)", "#1b6ca8", "o"),
        "Chile_EMSC": ("Subduction (Japan/Chile/Alaska)", "#1b6ca8", "o"),
        "Alaska_USGS": ("Subduction (Japan/Chile/Alaska)", "#1b6ca8", "o"),
        "SoCal": ("Strike-Slip (SoCal/NorCal/Turkey)", "#d95f02", "^"),
        "NorCal": ("Strike-Slip (SoCal/NorCal/Turkey)", "#d95f02", "^"),
        "Turkey_Aegean_EMSC": ("Strike-Slip (SoCal/NorCal/Turkey)", "#d95f02", "^"),
        "Italy_INGV": ("Extensional / Transpr. (Italy/NZ)", "#2e7d32", "s"),
        "NZ_GeoNet": ("Extensional / Transpr. (Italy/NZ)", "#2e7d32", "s"),
    }
    plotted: dict[str, dict] = {}
    for r in rep["posterior_atlas_h1"]["tectonic"]:
        p = unpack_theta_np(np.array(r["theta"]), use_stai=True)
        gl, col, mk = regime_map[r["region"]]
        plotted.setdefault(gl, {"x": [], "y": [], "c": col, "m": mk})
        plotted[gl]["x"].append(p["k0"])
        plotted[gl]["y"].append(p["d0"])

    vx, vy = [], []
    for r in rep["posterior_atlas_h1"]["volcanic"]:
        p = unpack_theta_np(np.array(r["theta"]), use_stai=True)
        vx.append(p["k0"])
        vy.append(p["d0"])
    if vx:
        plotted["Volcanic Swarms (Unadapted)"] = {"x": vx, "y": vy, "c": "#d62728", "m": "*"}

    for gl, d in plotted.items():
        sz = 82 if d["m"] == "*" else 34
        ax.scatter(d["x"], d["y"], c=d["c"], marker=d["m"], s=sz, alpha=0.74, edgecolors="white", lw=0.4, label=gl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Inferred Productivity $K_0$ (log scale)", fontweight="bold")
    ax.set_ylabel("Inferred Spatial Scale $d_0$ [km$^2$] (log scale)", fontweight="bold")
    ax.set_title("A. Out-of-Region Inferred Physical Posterior Atlas (6–72 h)", fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(True, which="both", alpha=0.25)

    ax2 = axes[1]
    cs1 = rep["csep_paired_summary"]["H1_6h_72h"]["grid_12"]
    arms = [
        ("C1b_QuakeZero_5SeedMixture", "QuakeZero (5-Mix)", "#1b6ca8"),
        ("EB11_MAP_ZeroCov", "EB11 MAP ($\\sigma=0$)", "#8c564b"),
        ("EB11_MAP_QZSigma", "EB11 MAP + QZ $\\sigma$", "#9467bd"),
        ("EB11_emp_Conv_Subcrit", "EB11 Conv. Subcrit.", "#d62728"),
        ("NeuralTPP_Branching", "Branching Neural TPP", "#2ca02c"),
    ]
    tests = [
        ("N_pass", "Number\n(N)"),
        ("S_pass", "Spatial\n(S)"),
        ("M_pass", "Magnitude\n(M)"),
        ("L_pass", "Spatial L\n($L_{\\mathrm{sp}}$)"),
        ("L_sm_pass", "Space-Mag\n($L_{\\mathrm{sm}}$)"),
        ("all4_pass", "All Four\n(All-4)"),
    ]
    x = np.arange(len(tests))
    w = 0.155
    for i, (ak, lbl, col) in enumerate(arms):
        ys = [cs1[ak][tk] * 100.0 for tk, _ in tests]
        ax2.bar(x + (i - 2) * w, ys, width=w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in tests], fontsize=8.0)
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Zero-Drop CSEP Pass Rate on 6–72 h (%)", fontweight="bold")
    ax2.set_title("B. POST-HOC CSEP Sub-Test & All-4 Diagnostic (6–72 h)", fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=3, fontsize=6.9, framealpha=0.95)
    ax2.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"fig_atlas_and_csep_subtests.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figure_4(rep: dict) -> None:
    """Figure 4: Volcanic Cross-Phenomenon Boundary + Null Control, Oracle, & Tip Ablation."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28})

    ax = axes[0]
    vh2 = rep["volcanic_zeroshot"]["horizons"]["H2_24h_7d"]
    v_arms = [
        ("B0_STAI", "Global\nMLE"),
        ("B0_Marginalized", "Global\nMarg."),
        ("C1b_QuakeZero_ZeroShot", "QuakeZero\n(Tectonic)"),
        ("B1_NoBetaUpdate", "EB 7p\n(Fix-$\\beta$)"),
        ("EB11_emp", "EB 11p\n(Conv.)"),
    ]
    x = np.arange(len(v_arms))
    w = 0.26
    tot = [vh2[k]["pooled_ll_per_ev"] for k, _ in v_arms]
    tm = [vh2[k]["pooled_ll_time"] for k, _ in v_arms]
    sp = [vh2[k]["pooled_ll_space"] for k, _ in v_arms]
    ax.bar(x - w, tot, width=w, color="#1b6ca8", label="Total LL")
    ax.bar(x, tm, width=w, color="#2e7d32", label="Temporal LL")
    ax.bar(x + w, sp, width=w, color="#d95f02", label="Spatial LL")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in v_arms], fontsize=8.0)
    ax.set_ylabel("Volcanic Swarm LL on 24 h–7 d (nats / event)", fontweight="bold")
    ax.set_title("A. Cross-Phenomenon Boundary: 22 Volcanic Swarms", fontweight="bold", pad=10)
    ax.set_ylim(-4.95, 5.45)
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    c2 = rep["comparisons"]["H2_24h_7d"]["C1b_QuakeZero"]
    ctrl_specs = [
        ("vs_N0_WrongSeq_C1b", "vs. Permuted-Seq\nNull Control"),
        ("vs_B2_OracleLocal_STAI", "vs. Regional\nOracle MLE"),
        ("vs_C2_QuakeZero_FaultEcho", "vs. QuakeZero +\nAnisotropic Tip"),
    ]
    x2 = np.arange(len(ctrl_specs))
    w2 = 0.34
    y1 = [c1[k]["pooled_dLL"] for k, _ in ctrl_specs]
    e1_lo = [c1[k]["pooled_dLL"] - c1[k]["pooled_ci95"][0] for k, _ in ctrl_specs]
    e1_hi = [c1[k]["pooled_ci95"][1] - c1[k]["pooled_dLL"] for k, _ in ctrl_specs]
    y2 = [c2[k]["pooled_dLL"] for k, _ in ctrl_specs]
    e2_lo = [c2[k]["pooled_dLL"] - c2[k]["pooled_ci95"][0] for k, _ in ctrl_specs]
    e2_hi = [c2[k]["pooled_ci95"][1] - c2[k]["pooled_dLL"] for k, _ in ctrl_specs]

    ax2.bar(x2 - w2 / 2, y1, width=w2, color="#1b6ca8", yerr=[e1_lo, e1_hi], capsize=4, label="Short Horizon (6–72 h)")
    ax2.bar(x2 + w2 / 2, y2, width=w2, color="#74add1", yerr=[e2_lo, e2_hi], capsize=4, label="Medium Horizon (24 h–7 d)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in ctrl_specs], fontsize=8.4)
    ax2.set_ylabel("Paired Gain of Clean QuakeZero (nats / event)", fontweight="bold")
    ax2.set_title("B. Null Control, Regional Oracle, & Tip Ablation (95% CI)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"fig_boundary_and_ablations.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    rep = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text())
    make_figure_1(rep)
    make_figure_2(rep)
    make_figure_3(rep)
    make_figure_4(rep)
    print("Generated 4 publication figures (PDF + PNG) in paper/ directly from JSON.")


if __name__ == "__main__":
    main()
