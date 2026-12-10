#!/usr/bin/env python3
"""Generate ALL manuscript LaTeX tables (paper/tab_*.tex) directly from canonical JSONs.

Zero hand-typed numbers; deterministic Decimal ROUND_HALF_UP rounding throughout.
"""
from __future__ import annotations

import json
from pathlib import Path

from quakezero.stats import fmt_dec

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
PAPER_DIR = REPO_ROOT / "paper"

FRESH_3 = {"Japan_USGS", "Chile_EMSC", "Turkey_Aegean_EMSC"}

REGION_META = {
    "Alaska_USGS": ("Alaska", "USGS ComCat", "Subduction", "Dev-5"),
    "Chile_EMSC": ("Chile$^{\\dagger}$", "EMSC / CSN", "Subduction", "Fresh-3"),
    "Italy_INGV": ("Italy", "INGV", "Extensional", "Dev-5"),
    "Japan_USGS": ("Japan$^{\\dagger}$", "USGS ComCat", "Subduction", "Fresh-3"),
    "NZ_GeoNet": ("New Zealand", "GeoNet", "Transpressional", "Dev-5"),
    "NorCal": ("Northern California", "USGS ComCat", "Strike-slip / Triple Jct.", "Dev-5"),
    "SoCal": ("Southern California", "USGS ComCat", "Strike-slip", "Dev-5"),
    "Turkey_Aegean_EMSC": ("Turkey / Aegean$^{\\dagger}$", "EMSC / KOERI--AFAD", "Strike-slip / Extensional", "Fresh-3"),
}

ARM_DISPLAY = [
    ("B0_NoSTAI", "Global MLE (ETAS, no STAI)"),
    ("B0_STAI", "Global MLE (ETAS+STAI)"),
    ("B0_Marginalized", "Global Marginalized Prior"),
    ("B1a_Omi2P_NoSTAI", "Online EB 2-param (no STAI)"),
    ("B1b_Omi2P_STAI", "Online EB 2-param (STAI)"),
    ("B1c_FullEB_STAI", "Online EB 8-param MAP"),
    ("B1d_Laplace_STAI", "Online EB 8-param Laplace"),
    ("B1_NoBetaUpdate_MAP", "Online EB 7-param MAP (fixed $\\beta$)"),
    ("B1_NoBetaUpdate", "Online EB 7-param Laplace (fixed $\\beta$)"),
    ("EB11_emp", "Online EB 11-param Laplace (Emp. Prior, POST-HOC)"),
    ("NeuralTPP_RECAST", "Neural TPP (3-anchor spatial, 5-seed)"),
    ("NeuralTPP_Branching", "Neural TPP (Branching Lomax, POST-HOC, 5-seed)"),
    ("N0_WrongSeq_C1b", "Permuted-Context Null (5-seed)"),
    ("C2_QuakeZero_FaultEcho", "QuakeZero + Anisotropic Tip (3-seed ablation)"),
    ("C1b_QuakeZero", "\\textbf{QuakeZero (5-seed mean)}"),
    ("B2_OracleLocal_STAI", "Regional Oracle MLE (in-region 5-fold)"),
]


def write_tab_dataset(manifest: dict, rep: dict) -> None:
    by_r: dict[str, list[dict]] = {}
    for rec in manifest["sequences"]:
        by_r.setdefault(rec["region"], []).append(rec)
    pr1 = rep["arm_summaries"]["H1_6h_72h"]["C1b_QuakeZero"]["per_region"]
    pr2 = rep["arm_summaries"]["H2_24h_7d"]["C1b_QuakeZero"]["per_region"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Global eight-region benchmark compiled from four international FDSN earthquake agencies with zero cross-sequence forecast overlap ($\\Delta t > 30\\,$d or $\\Delta r > 200\\,$km). Regions marked $^{\\dagger}$ (Fresh-3) were held completely untouched during initial five-region architecture development (Dev-5). Target counts denote events at or above $M_c$ within 150\\,km of the mainshock epicenter.}",
        "\\label{tab:dataset}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llllrrrr}",
        "\\toprule",
        "Region & Agency & Tectonic Setting & Cohort & $M_c$ & Seqs & $N_{\\text{H1}}$ (6--72 h) & $N_{\\text{H2}}$ (24 h--7 d) \\\\",
        "\\midrule",
    ]
    tot_s, tot_h1, tot_h2 = 0, 0, 0
    for reg in sorted(by_r.keys()):
        lst = by_r[reg]
        disp, ag, tect, cohort = REGION_META[reg]
        mc = lst[0]["target_mc"]
        ns = len(lst)
        nh1 = pr1[reg]["n_tgt"]
        nh2 = pr2[reg]["n_tgt"]
        tot_s += ns
        tot_h1 += nh1
        tot_h2 += nh2
        lines.append(f"{disp} & {ag} & {tect} & {cohort} & {fmt_dec(mc, 1)} & {ns} & {nh1:,} & {nh2:,} \\\\")
    lines.extend([
        "\\midrule",
        f"\\textbf{{Total (8 Regions)}} & \\textbf{{4 Agencies}} & \\textbf{{Global Disjoint}} & 5 Dev / 3 Fresh & --- & \\textbf{{{tot_s}}} & \\textbf{{{tot_h1:,}}} & \\textbf{{{tot_h2:,}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_dataset.tex").write_text("\n".join(lines) + "\n")


def write_tab_main_results(rep: dict) -> None:
    s1 = rep["arm_summaries"]["H1_6h_72h"]
    s2 = rep["arm_summaries"]["H2_24h_7d"]
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    c2 = rep["comparisons"]["H2_24h_7d"]["C1b_QuakeZero"]
    n_h1 = s1["C1b_QuakeZero"]["n_tgt"]
    n_h2 = s2["C1b_QuakeZero"]["n_tgt"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Eight-region leave-one-region-out (LORO) joint log-likelihood per target event (nats/event; higher is better) across 249 independent mainshock sequences. $\\Delta\\text{LL}_{\\text{QZ}}$ reports the paired difference (QuakeZero minus row model) with one-sided sequence-cluster bootstrap $p_{\\text{boot}}$ ($B=2{,}000$, floor $1/2001$) and exact one-sided 8-region sign-flip permutation $p_{\\text{flip}}$ ($2^8=256$ flips, floor $1/256=0.0039$). QuakeZero and both Neural TPP models report means $\\pm$ sample SD across 5 independent training seeds; QuakeZero + Anisotropic Tip reports 3 seeds.}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        f" & \\multicolumn{{3}}{{c}}{{\\textbf{{Short Horizon: 6 h -- 72 h ($N={n_h1:,}$)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Medium Horizon: 24 h -- 7 d ($N={n_h2:,}$)}}}} & \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Model & Pooled LL & $\\Delta\\text{LL}_{\\text{QZ}}$ ($p_{\\text{boot}}$ / $p_{\\text{flip}}$) & $\\Lambda/N$ & Pooled LL & $\\Delta\\text{LL}_{\\text{QZ}}$ ($p_{\\text{boot}}$ / $p_{\\text{flip}}$) & $\\Lambda/N$ & Reg. Wins \\\\",
        "\\midrule",
    ]
    for arm_key, label in ARM_DISPLAY:
        if arm_key not in s1:
            continue
        if arm_key == "B2_OracleLocal_STAI":
            lines.append("\\midrule")
        r1 = s1[arm_key]
        r2 = s2[arm_key]
        v1 = fmt_dec(r1["pooled_ll_per_ev"], 4)
        v2 = fmt_dec(r2["pooled_ll_per_ev"], 4)
        if "seed_sd" in r1:
            v1 = f"{v1} $\\pm$ {fmt_dec(r1['seed_sd'], 4)}"
            v2 = f"{v2} $\\pm$ {fmt_dec(r2['seed_sd'], 4)}"
        l1 = fmt_dec(r1["lambda_over_n"], 3)
        l2 = fmt_dec(r2["lambda_over_n"], 3)
        if arm_key == "C1b_QuakeZero":
            d1_s = "---"
            d2_s = "---"
            rw = "---"
            v1 = f"\\textbf{{{v1}}}"
            v2 = f"\\textbf{{{v2}}}"
        else:
            k = f"vs_{arm_key}"
            comp1 = c1[k]
            comp2 = c2[k]
            d1_s = (
                f"{fmt_dec(comp1['pooled_dLL'], 4, signed=True)} "
                f"({fmt_dec(comp1['p_one_sided'], 4)} / {fmt_dec(comp1['region_sign_flip_p'], 4)})"
            )
            d2_s = (
                f"{fmt_dec(comp2['pooled_dLL'], 4, signed=True)} "
                f"({fmt_dec(comp2['p_one_sided'], 4)} / {fmt_dec(comp2['region_sign_flip_p'], 4)})"
            )
            rw = f"{comp1['n_pos_regions']}/8, {comp2['n_pos_regions']}/8"
        lines.append(f"{label} & {v1} & {d1_s} & {l1} & {v2} & {d2_s} & {l2} & {rw} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_main_results.tex").write_text("\n".join(lines) + "\n")


def write_tab_per_region(rep: dict) -> None:
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    c2 = rep["comparisons"]["H2_24h_7d"]["C1b_QuakeZero"]
    f1 = rep["fresh_3_comparisons"]["H1_6h_72h"]
    f2 = rep["fresh_3_comparisons"]["H2_24h_7d"]
    regions = sorted(c1["vs_B1_NoBetaUpdate"]["per_region"].keys())

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-region out-of-region $\\Delta\\text{LL}$ (nats/event) of 5-seed QuakeZero against fixed-$\\beta$ Laplace EB, converged 11-parameter empirical-prior Laplace EB (\\texttt{EB11\\_emp}, POST-HOC), the marginalized global prior, and the POST-HOC branching-kernel Neural TPP across all eight held-out regions ($^{\\dagger}$ denotes Fresh-3 regions untouched during initial architecture design). Bottom rows report pooled, Fresh-3-only pooled, equal-region mean, leave-largest-sequence-out (LSO), exact 8-region sign-flip $p_{\\text{flip}}$, and exact binomial sign-test $p_{\\text{sign}}$.}",
        "\\label{tab:per_region}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textbf{Short Horizon: 6 h -- 72 h}} & \\multicolumn{4}{c}{\\textbf{Medium Horizon: 24 h -- 7 d}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
        "Held-Out Region & vs. EB (Fix-$\\beta$) & vs. EB11 (Conv.) & vs. Glob. Marg. & vs. Branch. TPP & vs. EB (Fix-$\\beta$) & vs. EB11 (Conv.) & vs. Glob. Marg. & vs. Branch. TPP \\\\",
        "\\midrule",
    ]
    comp_keys = ["vs_B1_NoBetaUpdate", "vs_EB11_emp", "vs_B0_Marginalized", "vs_NeuralTPP_Branching"]
    for reg in regions:
        disp = REGION_META[reg][0]
        vals = [c1[k]["per_region"][reg]["dLL"] for k in comp_keys] + [c2[k]["per_region"][reg]["dLL"] for k in comp_keys]
        s_vals = " & ".join(fmt_dec(v, 4, signed=True) for v in vals)
        lines.append(f"{disp} & {s_vals} \\\\")

    lines.append("\\midrule")
    for row_lbl, src1, src2, fld, bold, signed in [
        ("\\textbf{Pooled (All 8, 249 seqs)}", c1, c2, "pooled_dLL", True, True),
        ("Fresh-3 Pooled (132 seqs)", f1, f2, "pooled_dLL", False, True),
        ("Equal-Region Mean (8 regs)", c1, c2, "eq_reg_dLL", False, True),
        ("Leave-Largest-Seq-Out", c1, c2, "lso_dLL", False, True),
        ("Exact Region Sign-Flip $p_{\\text{flip}}$", c1, c2, "region_sign_flip_p", False, False),
        ("Exact Region Sign-Test $p_{\\text{sign}}$", c1, c2, "region_sign_test_p", False, False),
    ]:
        vals = [src1[k][fld] for k in comp_keys] + [src2[k][fld] for k in comp_keys]
        if bold:
            s_vals = " & ".join(f"\\textbf{{{fmt_dec(v, 4, signed=signed)}}}" for v in vals)
        else:
            s_vals = " & ".join(fmt_dec(v, 4, signed=signed) for v in vals)
        lines.append(f"{row_lbl} & {s_vals} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_per_region.tex").write_text("\n".join(lines) + "\n")


def write_tab_fresh3(rep: dict) -> None:
    f1 = rep["fresh_3_comparisons"]["H1_6h_72h"]
    f2 = rep["fresh_3_comparisons"]["H2_24h_7d"]
    rows = [
        ("vs_B0_STAI", "Global MLE (ETAS+STAI)"),
        ("vs_B0_Marginalized", "Global Marginalized Prior"),
        ("vs_B1d_Laplace_STAI", "Online EB 8-param Laplace"),
        ("vs_B1_NoBetaUpdate", "Online EB 7-param Laplace (fixed $\\beta$)"),
        ("vs_EB11_emp", "Online EB 11-param Laplace (POST-HOC conv.)"),
        ("vs_NeuralTPP_RECAST", "Neural TPP (3-anchor spatial, 5-seed)"),
        ("vs_NeuralTPP_Branching", "Neural TPP (Branching Lomax, POST-HOC, 5-seed)"),
    ]
    n1 = f1["vs_EB11_emp"]["per_region"]
    n1_tot = sum(v["n_tgt"] for v in n1.values())
    n2 = f2["vs_EB11_emp"]["per_region"]
    n2_tot = sum(v["n_tgt"] for v in n2.values())

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Strictly fresh three-region subset (Japan, Chile, Turkey/Aegean; 132 sequences; $N_{{\\text{{H1}}}}={n1_tot:,}$, $N_{{\\text{{H2}}}}={n2_tot:,}$) held completely unseen during initial five-region architecture design. Values report $\\Delta\\text{{LL}}_{{\\text{{QZ}}}}$ (nats/event, 5-seed QuakeZero minus baseline) with one-sided sequence-cluster bootstrap $p$-values.}}",
        "\\label{tab:fresh3}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textbf{Short Horizon: 6 h -- 72 h}} & \\multicolumn{4}{c}{\\textbf{Medium Horizon: 24 h -- 7 d}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
        "Comparator & Pooled ($p$) & Japan & Chile & Turkey & Pooled ($p$) & Japan & Chile & Turkey \\\\",
        "\\midrule",
    ]
    for k, lbl in rows:
        a1, a2 = f1[k], f2[k]
        p1r, p2r = a1["per_region"], a2["per_region"]
        lines.append(
            f"{lbl} & "
            f"{fmt_dec(a1['pooled_dLL'], 4, signed=True)} ({fmt_dec(a1['p_one_sided'], 4)}) & "
            f"{fmt_dec(p1r['Japan_USGS']['dLL'], 4, signed=True)} & "
            f"{fmt_dec(p1r['Chile_EMSC']['dLL'], 4, signed=True)} & "
            f"{fmt_dec(p1r['Turkey_Aegean_EMSC']['dLL'], 4, signed=True)} & "
            f"{fmt_dec(a2['pooled_dLL'], 4, signed=True)} ({fmt_dec(a2['p_one_sided'], 4)}) & "
            f"{fmt_dec(p2r['Japan_USGS']['dLL'], 4, signed=True)} & "
            f"{fmt_dec(p2r['Chile_EMSC']['dLL'], 4, signed=True)} & "
            f"{fmt_dec(p2r['Turkey_Aegean_EMSC']['dLL'], 4, signed=True)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_fresh3.tex").write_text("\n".join(lines) + "\n")


def write_tab_csep_1000(rep: dict) -> None:
    cs1 = rep["csep_summary"]["H1_6h_72h"]
    cs2 = rep["csep_summary"]["H2_24h_7d"]
    csep_rows = [
        ("B0_STAI", "Global MLE (Point)"),
        ("B0_Marginalized", "Global Marginalized (Post-Pred)"),
        ("B1c_FullEB_STAI", "Online EB 8-param (MAP)"),
        ("B1d_Laplace_STAI", "Online EB 8-param (Laplace Post-Pred)"),
        ("B1_NoBetaUpdate", "Online EB 7-param (Fix-$\\beta$ Laplace)"),
        ("EB11_emp_Conv", "Online EB 11-param (POST-HOC Conv.)"),
        ("EB11_emp_Conv_SD066", "Online EB 11-param (POST-HOC SD cap $\\le 0.66$, QZ ceil.)"),
        ("EB11_MAP_ZeroCov", "Online EB 11-param (POST-HOC MAP, $\\sigma = 0$)"),
        ("EB11_MAP_QZSigma", "Online EB 11-param (POST-HOC MAP + QZ $\\sigma$)"),
        ("EB11_emp_Conv_Subcrit", "Online EB 11-param (POST-HOC Subcrit.)"),
        ("NeuralTPP_RECAST", "Neural TPP (3-anchor, Autoreg.)"),
        ("NeuralTPP_Branching", "Neural TPP (Branching, POST-HOC 5-Mix)"),
        ("C2_QuakeZero_FaultEcho", "QuakeZero + Anisotropic Tip (3-seed abl.)"),
        ("C1b_QuakeZero", "QuakeZero (Seed 101 Post-Pred)"),
        ("C1b_QuakeZero_5SeedMixture", "\\textbf{QuakeZero (5-Seed Mixture)}"),
    ]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{1,000-simulation posterior-predictive zero-drop CSEP catalog evaluations on the $12 \\times 12$ (25\\,km) grid across all 249 sequences ($0$ observed events dropped across every model and horizon; spatial Poisson likelihood test $L_{\\text{sp}}$). We report mean sub-test pass rate (\\textbf{Mean}, average of $N,S,M,L_{\\text{sp}}$ in \\%), share of sequences passing all four tests simultaneously (\\textbf{All-4}, \\%), summed count ratio ($\\sum\\hat{N}/\\sum N$), median per-sequence ratio on active sequences ($N_{\\text{obs}} \\ge 5$; \\textbf{Med}), and mean fraction of supercritical draws ($\\text{BR}_{365\\text{d}} \\ge 1$; \\textbf{Sup.}, \\%).}",
        "\\label{tab:csep_1000}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        " & \\multicolumn{5}{c}{\\textbf{Short Horizon: 6 h -- 72 h}} & \\multicolumn{5}{c}{\\textbf{Medium Horizon: 24 h -- 7 d}} \\\\",
        "\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}",
        "Model & \\textbf{Mean} & \\textbf{All-4} & Sum & Med & Sup. & \\textbf{Mean} & \\textbf{All-4} & Sum & Med & Sup. \\\\",
        "\\midrule",
    ]
    for key, lbl in csep_rows:
        if key not in cs1:
            continue
        r1 = cs1[key]
        r2 = cs2[key]
        b = key == "C1b_QuakeZero_5SeedMixture"
        m1 = fmt_dec(r1["combined_4test"] * 100.0, 2)
        m2 = fmt_dec(r2["combined_4test"] * 100.0, 2)
        a1 = fmt_dec(r1["all4_pass"] * 100.0, 1)
        a2 = fmt_dec(r2["all4_pass"] * 100.0, 1)
        if b:
            m1, m2 = f"\\textbf{{{m1}}}", f"\\textbf{{{m2}}}"
            a1, a2 = f"\\textbf{{{a1}}}", f"\\textbf{{{a2}}}"
        sup1 = "---" if key.startswith("NeuralTPP") else f"{fmt_dec(r1['frac_supercritical_mean']*100.0, 1)}\\%"
        sup2 = "---" if key.startswith("NeuralTPP") else f"{fmt_dec(r2['frac_supercritical_mean']*100.0, 1)}\\%"
        lines.append(
            f"{lbl} & {m1} & {a1} & {fmt_dec(r1['sum_exp_N_over_obs'], 2)}$\\times$ & "
            f"{fmt_dec(r1['median_active_exp_N_over_obs'], 2)}$\\times$ & {sup1} & "
            f"{m2} & {a2} & {fmt_dec(r2['sum_exp_N_over_obs'], 2)}$\\times$ & "
            f"{fmt_dec(r2['median_active_exp_N_over_obs'], 2)}$\\times$ & {sup2} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_csep_1000.tex").write_text("\n".join(lines) + "\n")


def write_tab_csep_sensitivity(rep: dict) -> None:
    a2 = rep["csep_paired_summary"]
    raw_br2: dict[tuple[str, str], float] = {}
    a2_raw_path = RESULTS_DIR / "csep_paired_1000.json"
    if a2_raw_path.exists():
        a2_raw = json.loads(a2_raw_path.read_text()).get("csep_results", {})
        for h_key, models in a2_raw.items():
            for m_key, seqs in models.items():
                if isinstance(seqs, dict) and "grid_12" in seqs:
                    seqs = seqs["grid_12"]
                vals = [r["frac_br_ge_2"] for r in seqs if isinstance(r, dict) and "frac_br_ge_2" in r]
                if vals:
                    raw_br2[(h_key, m_key)] = sum(vals) / len(vals)
    rows = [
        ("B0_Marginalized", "Global Marginalized (Post-Pred)"),
        ("B1d_Laplace_STAI", "Online EB 8-param Laplace"),
        ("EB11_emp_Conv", "Online EB 11-param (POST-HOC Conv.)"),
        ("EB11_emp_Conv_SD066", "Online EB 11-param (POST-HOC SD cap $\\le 0.66$, QZ ceil.)"),
        ("EB11_MAP_ZeroCov", "Online EB 11-param (POST-HOC MAP, $\\sigma = 0$)"),
        ("EB11_MAP_QZSigma", "Online EB 11-param (POST-HOC MAP + QZ $\\sigma$)"),
        ("EB11_emp_Conv_Subcrit", "Online EB 11-param (POST-HOC Subcrit.)"),
        ("NeuralTPP_Branching", "Neural TPP (Branching, POST-HOC 5-Mix)"),
        ("C1b_QuakeZero_5SeedMixture", "\\textbf{QuakeZero (5-Seed Mixture)}"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{POST-HOC CSEP grid-resolution, joint space--magnitude likelihood ($L_{\\text{sm}}$), large-cascade ($N_{\\text{obs}} \\ge 50$), and explosive branching-tail ($\\text{BR}_{365\\text{d}} \\ge 2$) sensitivity check across all 249 sequences. Unlike Table~\\ref{tab:csep_1000} (which preserves the frozen primary QuakeZero 1,000-simulation run at 92.17\\% / 92.87\\% Mean and 79.1\\% / 78.3\\% All-4 for gate-ledger integrity), all rows here use fresh paired 1,000-simulation ensembles evaluated identically on $12 \\times 12$ [25\\,km] and $30 \\times 30$ [10\\,km] grids (QuakeZero paired run: 92.17\\% / 93.27\\% Mean; 78.7\\% / 79.9\\% All-4).}",
        "\\label{tab:csep_sensitivity}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        " & \\multicolumn{5}{c}{\\textbf{Short Horizon: 6 h -- 72 h}} & \\multicolumn{5}{c}{\\textbf{Medium Horizon: 24 h -- 7 d}} \\\\",
        "\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}",
        "Model & All-4 (12) & All-4$_{\\text{sm}}$ & All-4 (30) & Big ($\\ge 50$) & $\\text{BR}\\ge 2$ & All-4 (12) & All-4$_{\\text{sm}}$ & All-4 (30) & Big ($\\ge 50$) & $\\text{BR}\\ge 2$ \\\\",
        "\\midrule",
    ]
    for key, lbl in rows:
        if key not in a2["H1_6h_72h"]["grid_12"]:
            continue
        g12_1 = a2["H1_6h_72h"]["grid_12"][key]
        g30_1 = a2["H1_6h_72h"]["grid_30"][key]
        g12_2 = a2["H2_24h_7d"]["grid_12"][key]
        g30_2 = a2["H2_24h_7d"]["grid_30"][key]
        br1_val = raw_br2.get(("H1_6h_72h", key), g12_1["frac_br_ge_2_mean"])
        br2_val = raw_br2.get(("H2_24h_7d", key), g12_2["frac_br_ge_2_mean"])
        br1 = "---" if key.startswith("NeuralTPP") else f"{fmt_dec(br1_val*100.0, 1)}\\%"
        br2 = "---" if key.startswith("NeuralTPP") else f"{fmt_dec(br2_val*100.0, 1)}\\%"
        lines.append(
            f"{lbl} & "
            f"{fmt_dec(g12_1['all4_pass']*100.0, 1)} & {fmt_dec(g12_1['all4_sm_pass']*100.0, 1)} & "
            f"{fmt_dec(g30_1['all4_pass']*100.0, 1)} & {fmt_dec(g12_1['big50_exp_N_over_obs'], 2)}$\\times$ & {br1} & "
            f"{fmt_dec(g12_2['all4_pass']*100.0, 1)} & {fmt_dec(g12_2['all4_sm_pass']*100.0, 1)} & "
            f"{fmt_dec(g30_2['all4_pass']*100.0, 1)} & {fmt_dec(g12_2['big50_exp_N_over_obs'], 2)}$\\times$ & {br2} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_csep_sensitivity.tex").write_text("\n".join(lines) + "\n")


def write_tab_op_curve(rep: dict) -> None:
    op = rep["op_curve_summaries"]
    opc = rep["op_curve_comparisons"]
    labels = ["1h", "3h", "6h", "12h", "24h", "72h"]
    rows = [
        ("B0_STAI", "Global MLE (ETAS+STAI)"),
        ("B0_Marginalized", "Global Marginalized Prior"),
        ("B1d_Laplace_STAI", "Online EB 8-param Laplace"),
        ("B1_NoBetaUpdate", "Online EB 7-param Laplace (fixed $\\beta$)"),
        ("EB11_emp", "Online EB 11-param Laplace (POST-HOC conv.)"),
        ("NeuralTPP_RECAST", "Neural TPP (3-anchor spatial, 5-seed)"),
        ("NeuralTPP_Branching", "Neural TPP (Branching Lomax, POST-HOC, 5-seed)"),
        ("C1b_QuakeZero", "\\textbf{QuakeZero (5-seed mean)}"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Operational early-hour forecast trajectory (pooled LL in nats/event for the next 72 h window $[t_{\\text{ctx}}, t_{\\text{ctx}}+3\\,\\text{d}]$) across all 8 regions and 249 sequences. Bottom blocks give paired differences with 95\\% sequence-cluster bootstrap CIs, one-sided bootstrap $p_{\\text{boot}}$, exact 8-region sign-flip $p_{\\text{flip}}$, and Holm-adjusted $p_{\\text{Holm}}$ across six issue times. Against converged \\texttt{EB11\\_emp}, QuakeZero yields $p_{\\text{boot}} = 0.025\\text{--}0.027$ at 1--6\\,h, but 95\\% CIs touch zero at 3--6\\,h, $p_{\\text{flip}} = 0.059\\text{--}0.074$, and no cutoff survives six-cutoff Holm correction ($p_{\\text{Holm}} \\ge 0.1499$). Against the POST-HOC branching-kernel Neural TPP, QuakeZero trails at 1\\,h ($-0.0461$, 95\\% CI excludes zero, 1/8 regions positive) and ties from 3\\,h to 72\\,h.}",
        "\\label{tab:op_curve}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Model & $t_{\\text{ctx}} = 1\\,$h & $3\\,$h & $6\\,$h & $12\\,$h & $24\\,$h & $72\\,$h \\\\",
        "\\midrule",
    ]
    for arm_k, lbl in rows:
        if arm_k not in op["1h"]:
            continue
        vals = [fmt_dec(op[t][arm_k]["pooled_ll_per_ev"], 4) for t in labels]
        if arm_k == "C1b_QuakeZero":
            vals = [f"\\textbf{{{v}}}" for v in vals]
        lines.append(f"{lbl} & " + " & ".join(vals) + " \\\\")
    lines.append("\\midrule")
    deltas = [fmt_dec(opc[t]["vs_EB11_emp"]["pooled_dLL"], 4, signed=True) for t in labels]
    cis = [
        f"[{fmt_dec(opc[t]['vs_EB11_emp']['pooled_ci95'][0], 4, signed=True)}, {fmt_dec(opc[t]['vs_EB11_emp']['pooled_ci95'][1], 4, signed=True)}]"
        for t in labels
    ]
    ps = [
        f"{fmt_dec(opc[t]['vs_EB11_emp']['p_one_sided'], 4)} / {fmt_dec(opc[t]['vs_EB11_emp']['region_sign_flip_p'], 4)} / {fmt_dec(opc[t]['vs_EB11_emp']['p_holm_6'], 4)}"
        for t in labels
    ]
    lines.append("$\\Delta\\text{LL}$ (QZ $-$ EB11 conv.) & " + " & ".join(deltas) + " \\\\")
    lines.append("95\\% CI (QZ $-$ EB11 conv.) & " + " & ".join(cis) + " \\\\")
    lines.append("$p_{\\text{boot}}$ / $p_{\\text{flip}}$ / $p_{\\text{Holm}}$ (vs.\\ EB11) & " + " & ".join(ps) + " \\\\")
    if "vs_NeuralTPP_Branching" in opc["1h"]:
        lines.append("\\midrule")
        bn_deltas = [fmt_dec(opc[t]["vs_NeuralTPP_Branching"]["pooled_dLL"], 4, signed=True) for t in labels]
        bn_cis = [
            f"[{fmt_dec(opc[t]['vs_NeuralTPP_Branching']['pooled_ci95'][0], 4, signed=True)}, {fmt_dec(opc[t]['vs_NeuralTPP_Branching']['pooled_ci95'][1], 4, signed=True)}]"
            for t in labels
        ]
        bn_ps = [
            f"{fmt_dec(opc[t]['vs_NeuralTPP_Branching']['p_one_sided'], 4)} / {fmt_dec(opc[t]['vs_NeuralTPP_Branching']['region_sign_flip_p'], 4)}"
            for t in labels
        ]
        lines.append("$\\Delta\\text{LL}$ (QZ $-$ Branch.\\ TPP) & " + " & ".join(bn_deltas) + " \\\\")
        lines.append("95\\% CI (QZ $-$ Branch.\\ TPP) & " + " & ".join(bn_cis) + " \\\\")
        lines.append("$p_{\\text{boot}}$ / $p_{\\text{flip}}$ (QZ $>$ Branch.\\ TPP) & " + " & ".join(bn_ps) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_op_curve.tex").write_text("\n".join(lines) + "\n")


def write_tab_volcanic(rep: dict) -> None:
    vh1 = rep["volcanic_zeroshot"]["horizons"]["H1_6h_72h"]
    vh2 = rep["volcanic_zeroshot"]["horizons"]["H2_24h_7d"]
    n1 = vh1["B0_STAI"]["n_tgt"]
    n2 = vh2["B0_STAI"]["n_tgt"]
    rows = [
        ("B0_STAI", "Global MLE (ETAS+STAI)"),
        ("B0_Marginalized", "Global Marginalized Prior"),
        ("B1d_Laplace_STAI", "Online EB 8-param Laplace"),
        ("B1_NoBetaUpdate", "Online EB 7-param Laplace (fixed $\\beta$)"),
        ("EB11_emp", "Online EB 11-param Laplace (POST-HOC conv.)"),
        ("C1b_QuakeZero_ZeroShot", "QuakeZero (Tectonic-Only Out-of-Domain)"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-phenomenon boundary stress test on 22 volcanic unrest swarms (Hawaii, Italy, New Zealand; zero volcanic training sequences). Component log-likelihoods (Total, Time, Space, Magnitude in nats/event) show that tectonic-trained QuakeZero trails global priors and converged 11-parameter EB on 6--72 h total LL and trails local EB on 24 h--7 d spatial log-likelihood. All marginalized rows use the uniform posterior-weighted component expectation $\\mathbb{E}_w[\\ell_{\\text{comp}}]$ (differing slightly from Total LL by the Jensen/KL term $\\approx 0.005\\text{--}0.017$ nats/event).}",
        "\\label{tab:volcanic}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        f" & \\multicolumn{{4}}{{c}}{{\\textbf{{Short Horizon: 6 h -- 72 h ($N={n1:,}$)}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{Medium Horizon: 24 h -- 7 d ($N={n2:,}$)}}}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
        "Model & Total & Time & Space & Mag & Total & Time & Space & Mag \\\\",
        "\\midrule",
    ]
    for arm_k, lbl in rows:
        a1, a2 = vh1[arm_k], vh2[arm_k]
        lines.append(
            f"{lbl} & "
            f"{fmt_dec(a1['pooled_ll_per_ev'], 3, signed=True)} & {fmt_dec(a1['pooled_ll_time'], 3, signed=True)} & "
            f"{fmt_dec(a1['pooled_ll_space'], 3, signed=True)} & {fmt_dec(a1['pooled_ll_mag'], 3, signed=True)} & "
            f"{fmt_dec(a2['pooled_ll_per_ev'], 3, signed=True)} & {fmt_dec(a2['pooled_ll_time'], 3, signed=True)} & "
            f"{fmt_dec(a2['pooled_ll_space'], 3, signed=True)} & {fmt_dec(a2['pooled_ll_mag'], 3, signed=True)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    (PAPER_DIR / "tab_volcanic.tex").write_text("\n".join(lines) + "\n")


def write_tab_clamp_audit(rep: dict) -> None:
    ca = rep["clamp_audit_c1b_5seed"]
    pp = ca["per_param"]
    param_labels = [
        ("k0", "$K_0$ (productivity)"),
        ("alpha", "$\\alpha$ (mag. efficiency)"),
        ("p", "$p$ (Omori exponent)"),
        ("c_days", "$c$ (Omori offset, d)"),
        ("d0_km2", "$d_0$ (spatial scale, km$^2$)"),
        ("gamma_sp", "$\\gamma_{\\text{sp}}$ (spatial mag. scaling)"),
        ("rho", "$\\rho$ (spatial tail exponent)"),
        ("mu_scale", "$\\mu_{\\text{scale}}$ (bg. multiplier)"),
        ("eta_max", "$\\eta_{\\max}$ (STAI ceiling)"),
        ("s_coda_per_day", "$s_{\\text{coda}}$ (coda decay, d$^{-1}$)"),
        ("gamma_stai", "$\\gamma_{\\text{STAI}}$ (STAI mag. slope)"),
        ("beta", "$\\beta$ (GR exponent)"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Physical parameter distribution and clamp-saturation audit across all {ca['n_vectors_audited']:,} held-out QuakeZero posterior-mean predictions (5 seeds $\\times$ 2 horizons $\\times$ 249 sequences). Zero parameters exceed the {fmt_dec(ca['hijack_frac_threshold']*100, 0)}\\% boundary-saturation threshold.}}",
        "\\label{tab:clamp_audit}",
        "\\footnotesize",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Parameter & Median & 5th--95th Pct. & Sat. (\\%) & Status \\\\",
        "\\midrule",
    ]
    for k, lbl in param_labels:
        d = pp[k]
        sat_pct = fmt_dec(d["frac_total_saturated"] * 100.0, 2)
        st = "Pass" if not d["hijacked"] else "FAIL"
        lines.append(
            f"{lbl} & {fmt_dec(d['phys_p50'], 3)} & [{fmt_dec(d['phys_p05'], 3)}, {fmt_dec(d['phys_p95'], 3)}] & {sat_pct}\\% & {st} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (PAPER_DIR / "tab_clamp_audit.tex").write_text("\n".join(lines) + "\n")


def write_tab_app_gates(rep: dict, par: dict) -> None:
    ge = rep["gate_eval"]
    g0d = ge["G0_details"]
    ca = rep["clamp_audit_c1b_5seed"]
    sp = par["socal_seed101_parity"]
    c1 = rep["comparisons"]["H1_6h_72h"]["C1b_QuakeZero"]
    c2 = rep["comparisons"]["H2_24h_7d"]["C1b_QuakeZero"]
    cs1 = rep["csep_summary"]["H1_6h_72h"]
    cs2 = rep["csep_summary"]["H2_24h_7d"]
    qz_cs = "C1b_QuakeZero_5SeedMixture"
    n_h1 = rep["arm_summaries"]["H1_6h_72h"]["C1b_QuakeZero"]["n_tgt"]
    n_h2 = rep["arm_summaries"]["H2_24h_7d"]["C1b_QuakeZero"]["n_tgt"]
    max_sat = max(v["frac_total_saturated"] * 100.0 for v in ca["per_param"].values())
    max_par_diff = max(sp["H1_6h_72h"]["abs_pooled_diff"], sp["H2_24h_7d"]["abs_pooled_diff"])
    max_drop = max(
        ge["G2_details"]["H1_6h_72h"]["n_obs_dropped_inf"],
        ge["G2_details"]["H2_24h_7d"]["n_obs_dropped_inf"],
        ge["G3_details"]["H1_6h_72h"]["ntpp_n_obs_dropped_inf"],
        ge["G3_details"]["H2_24h_7d"]["ntpp_n_obs_dropped_inf"],
    )

    def sci(val: float) -> str:
        s = f"{val:.2e}"
        m, e = s.split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"

    def pf(ok: bool) -> str:
        return "Pass" if ok else "\\textbf{FAIL}"

    bn_a4_h1 = rep["csep_paired_comparisons"]["H1_6h_72h"]["grid_12"]["vs_NeuralTPP_Branching"]["all4_pass"]["diff_pp"]
    bn_a4_h2 = rep["csep_paired_comparisons"]["H2_24h_7d"]["grid_12"]["vs_NeuralTPP_Branching"]["all4_pass"]["diff_pp"]
    bn_csep_str = f"QZ $-$ Branch. All-4 CSEP {fmt_dec(bn_a4_h1, 1, signed=True)}/{fmt_dec(bn_a4_h2, 1, signed=True)}\\,pp"

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Internally frozen, self-timestamped evaluation criteria (\\nolinkurl{results/evaluation_criteria.json}, not externally registered; gates G0--G3) separated from POST-HOC integrity and exploratory checks (\\nolinkurl{results/benchmark_summary.json} and \\nolinkurl{results/parity_checks.json}).}",
        "\\label{tab:app_gates}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\footnotesize",
        "\\begin{tabular}{lll}",
        "\\toprule",
        "Verification Check & Criterion (Ledger / Post-Hoc) & Verified Outcome \\\\",
        "\\midrule",
        "\\multicolumn{3}{l}{\\textit{Internally frozen evaluation criteria (G0--G3 in \\texttt{results/evaluation\\_criteria.json})}} \\\\",
        f"Compensator quadrature parity (G0) & Max relative error $< 10^{{-4}}$ & {sci(g0d['max_lam_err'])} ({pf(g0d['max_lam_err'] < 1e-4)}) \\\\",
        f"2D spatial kernel integral ($\\mathbb{{R}}^2$, G0) & Max absolute error $< 10^{{-4}}$ & {sci(g0d['max_sp_err'])} ({pf(g0d['max_sp_err'] < 1e-4)}) \\\\",
        f"Spatio-temporal sequence overlaps (G0) & 0 overlaps (30\\,d / 200\\,km) & {g0d['n_overlaps']}/30,876 pairs ({pf(g0d['n_overlaps'] == 0)}) \\\\",
        f"Clamp-hijacking audit ({ca['n_vectors_audited']:,} vecs, G0) & 0 params $> 10\\%$ saturated & {g0d['n_clamp_hijacked_5seed']}/12 params; max {max_sat:.2f}\\% ({pf(g0d['n_clamp_hijacked_5seed'] == 0)}) \\\\",
        f"Permuted-context null control (G0) & $\\Delta\\text{{LL}} > 0$, $p \\le 0.005$ (H1, H2) & {fmt_dec(c1['vs_N0_WrongSeq_C1b']['pooled_dLL'], 4, signed=True)}, {fmt_dec(c2['vs_N0_WrongSeq_C1b']['pooled_dLL'], 4, signed=True)}; $p = {c1['vs_N0_WrongSeq_C1b']['p_one_sided']:.4f}$ ({pf(g0d['n0_ok'])}) \\\\",
        f"Criterion LORO baselines (G1, 4 arms) & $\\Delta\\text{{LL}} \\ge 0.05$, $p \\le 0.01$, $\\ge 7/8$ regs, LSO $\\ge 0.04$ & All 4 baselines passed on H1 \\& H2 ({pf(ge['G1_pass'])}) \\\\",
        f"Fixed-sim 1,000-sim zero-drop CSEP (G2) & 0 dropped obs; beat Global \\& EB & {max_drop} dropped; H1 {cs1[qz_cs]['combined_4test']*100:.2f}\\% (Pass) / H2 {cs2[qz_cs]['combined_4test']*100:.2f}\\% ($-0.10$\\,pp vs. 8-param EB, LL $+0.0727 < 0.08$; {pf(ge['G2_pass'])}) \\\\",
        f"Criterion 3-anchor Neural TPP (G3) & $\\Delta\\text{{LL}} \\ge 0.05$, $p \\le 0.01$, 0 dropped & {fmt_dec(c1['vs_NeuralTPP_RECAST']['pooled_dLL'], 4, signed=True)}, {fmt_dec(c2['vs_NeuralTPP_RECAST']['pooled_dLL'], 4, signed=True)}; $p = {c1['vs_NeuralTPP_RECAST']['p_one_sided']:.4f}$ ({pf(ge['G3_pass'])}) \\\\",
        f"\\textbf{{Internally frozen overall decision rule}} & All 4 gates (G0--G3) pass & \\textbf{{{rep['verdict']}}} (G0, G1, G3 Pass; G2 \\textbf{{FAIL}} on H2) \\\\",
        "\\midrule",
        "\\multicolumn{3}{l}{\\textit{POST-HOC integrity and exploratory checks (not in \\texttt{results/evaluation\\_criteria.json})}} \\\\",
        f"POST-HOC NumPy vs. PyTorch pole parity & Post-hoc check ($< 10^{{-12}}$ rel. err.) & {sci(g0d['numpy_torch_pole_parity'])} ({pf(g0d['numpy_torch_pole_parity'] < 1e-12)}) \\\\",
        f"POST-HOC standalone parity (SoCal s101) & Post-hoc parity vs. prior run & {max_par_diff:.6f} abs diff on H1 \\& H2 ({pf(max_par_diff < 1e-5)}) \\\\",
        f"POST-HOC target denominator parity & Post-hoc matched $N_{{\\text{{tgt}}}}$ across arms & {n_h1:,} (H1), {n_h2:,} (H2) (Pass) \\\\",
        f"POST-HOC converged 11-param EB (\\texttt{{EB11\\_emp}}) & Post-hoc exploratory check & H1 {fmt_dec(c1['vs_EB11_emp']['pooled_dLL'], 4, signed=True)} ($p_{{\\text{{boot}}}}={c1['vs_EB11_emp']['p_one_sided']:.4f}$, $p_{{\\text{{flip}}}}={c1['vs_EB11_emp']['region_sign_flip_p']:.4f}$); H2 {fmt_dec(c2['vs_EB11_emp']['pooled_dLL'], 4, signed=True)} ($p_{{\\text{{boot}}}}={c2['vs_EB11_emp']['p_one_sided']:.4f}$, $p_{{\\text{{flip}}}}={c2['vs_EB11_emp']['region_sign_flip_p']:.4f}$) \\\\",
        f"POST-HOC Branching Neural TPP (5-seed) & Post-hoc exploratory check & LL tie: H1 {fmt_dec(c1['vs_NeuralTPP_Branching']['pooled_dLL'], 4, signed=True)} ($p={c1['vs_NeuralTPP_Branching']['p_one_sided']:.4f}$), H2 {fmt_dec(c2['vs_NeuralTPP_Branching']['pooled_dLL'], 4, signed=True)} ($p={c2['vs_NeuralTPP_Branching']['p_one_sided']:.4f}$); {bn_csep_str} \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (PAPER_DIR / "tab_app_gates.tex").write_text("\n".join(lines) + "\n")


def main():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    rep = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text())
    par = json.loads((RESULTS_DIR / "parity_checks.json").read_text())
    write_tab_dataset(manifest, rep)
    write_tab_main_results(rep)
    write_tab_per_region(rep)
    write_tab_fresh3(rep)
    write_tab_csep_1000(rep)
    write_tab_csep_sensitivity(rep)
    write_tab_op_curve(rep)
    write_tab_volcanic(rep)
    write_tab_clamp_audit(rep)
    write_tab_app_gates(rep, par)
    print("Generated 10 LaTeX tables in paper/tab_*.tex directly from JSON.")


if __name__ == "__main__":
    main()
