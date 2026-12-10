#!/usr/bin/env python3
"""Consolidate 5-seed QuakeZero, Neural TPP baselines, converged 11-parameter EB,
paired 12x12/30x30 1,000-sim zero-drop CSEP, and volcanic swarm evaluations;
verify evaluation criteria (G0-G3) in results/evaluation_criteria.json; and write
results/benchmark_summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from quakezero.baselines import summarize_metrics
from quakezero.etas_core import audit_clamp_hijacking
from quakezero.stats import csep_cluster_bootstrap, sequence_cluster_bootstrap

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
HORIZONS = ["H1_6h_72h", "H2_24h_7d"]
OP_LABELS = ["1h", "3h", "6h", "12h", "24h", "72h"]
SEEDS_5 = [101, 202, 303, 404, 505]


def _sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-p0", type=str, default=str(RESULTS_DIR / "upstream" / "global_baselines.json"))
    ap.add_argument("--upstream-p1", type=str, default=str(RESULTS_DIR / "upstream" / "three_seed_fortify.json"))
    ap.add_argument("--upstream-csep", type=str, default=str(RESULTS_DIR / "upstream" / "csep_reference.json"))
    ap.add_argument("--upstream-volc", type=str, default=str(RESULTS_DIR / "upstream" / "volcanic_reference.json"))
    args = ap.parse_args()

    criteria = json.loads((RESULTS_DIR / "evaluation_criteria.json").read_text())
    p0_path = Path(args.upstream_p0)
    p1_path = Path(args.upstream_p1)
    csep_path = Path(args.upstream_csep)
    volc_path = Path(args.upstream_volc)

    p0 = json.loads(p0_path.read_text())
    p1 = json.loads(p1_path.read_text())
    csep_s5 = json.loads(csep_path.read_text())
    volc = json.loads(volc_path.read_text())

    qz_extra = json.loads((RESULTS_DIR / "extra_seeds_eval.json").read_text())
    parity = json.loads((RESULTS_DIR / "parity_checks.json").read_text())
    ntpp = json.loads((RESULTS_DIR / "neural_tpp_benchmark.json").read_text())
    ntpp_csep = json.loads((RESULTS_DIR / "neural_tpp_csep_1000.json").read_text())
    csep_v2_path = RESULTS_DIR / "csep_v2_corrected.json"
    csep_v2 = json.loads(csep_v2_path.read_text()) if csep_v2_path.exists() else None
    eb11_conv_path = RESULTS_DIR / "eb11_converged.json"
    eb11_conv = json.loads(eb11_conv_path.read_text()) if eb11_conv_path.exists() else None
    csep_paired_path = RESULTS_DIR / "csep_paired_1000.json"
    csep_paired = json.loads(csep_paired_path.read_text()) if csep_paired_path.exists() else None
    bntpp_v2_path = RESULTS_DIR / "branching_ntpp_csep.json"
    bntpp_path = bntpp_v2_path if bntpp_v2_path.exists() else (RESULTS_DIR / "branching_ntpp_v1_csep.json")
    bntpp = json.loads(bntpp_path.read_text()) if bntpp_path.exists() else None
    eb_ctrl_csep_path = RESULTS_DIR / "eb_covariance_controls.json"
    eb_ctrl_csep = json.loads(eb_ctrl_csep_path.read_text()) if eb_ctrl_csep_path.exists() else None
    cpu_lat_path = RESULTS_DIR / "cpu_latency_benchmark.json"
    cpu_lat = json.loads(cpu_lat_path.read_text()) if cpu_lat_path.exists() else None
    qz_5seed_csep_path = RESULTS_DIR / "csep_v1_baseline.json"
    qz_5seed_csep = json.loads(qz_5seed_csep_path.read_text()) if qz_5seed_csep_path.exists() else None

    # 1. Merge C1b_QuakeZero & N0_WrongSeq_C1b across ALL 5 independent seeds [101, 202, 303, 404, 505]
    qz_arms = ["C1b_QuakeZero", "N0_WrongSeq_C1b"]
    per_seed_5 = {str(s): {h: {a: [] for a in qz_arms} for h in HORIZONS} for s in SEEDS_5}
    for s_str in ["101", "202", "303"]:
        for h in HORIZONS:
            for a in qz_arms:
                per_seed_5[s_str][h][a] = p1["records_per_seed"][s_str][h][a]
    for s_str in ["404", "505"]:
        for h in HORIZONS:
            for a in qz_arms:
                per_seed_5[s_str][h][a] = qz_extra["records_per_seed"][s_str][h][a]

    # Build 5-seed mean records per sequence
    qz_5seed_mean = {h: {a: [] for a in qz_arms} for h in HORIZONS}
    for h in HORIZONS:
        for a in qz_arms:
            by_seq: dict[str, list[dict]] = {}
            for s_str in [str(s) for s in SEEDS_5]:
                for rec in per_seed_5[s_str][h][a]:
                    by_seq.setdefault(rec["seq_id"], []).append(rec)
            for seq_id in sorted(by_seq.keys()):
                lst = by_seq[seq_id]
                assert len(lst) == 5, f"Expected 5 seeds for {a} {h} {seq_id}, got {len(lst)}"
                r0 = lst[0]
                qz_5seed_mean[h][a].append({
                    "seq_id": seq_id,
                    "region": r0["region"],
                    "n_tgt": r0["n_tgt"],
                    "ll_total": float(np.mean([x["ll_total"] for x in lst])),
                    "ll_time": float(np.mean([x["ll_time"] for x in lst])),
                    "ll_space": float(np.mean([x["ll_space"] for x in lst])),
                    "ll_mag": float(np.mean([x["ll_mag"] for x in lst])),
                    "lambda_obs": float(np.mean([x["lambda_obs"] for x in lst])),
                    "ll_total_seed_sd": float(np.std([x["ll_total"] for x in lst], ddof=1)),
                    "theta_5seed_mean": np.mean([x["theta"] for x in lst], axis=0).tolist(),
                    "sigma_5seed_mean": np.mean([x["sigma"] for x in lst], axis=0).tolist(),
                })

    # Per-seed summaries for C1b_QuakeZero (5 seeds), C2_QuakeZero_FaultEcho (3 seeds), NeuralTPP_RECAST (5 seeds)
    qz_per_seed_sum = {
        str(s): {h: {a: summarize_metrics(per_seed_5[str(s)][h][a]) for a in qz_arms} for h in HORIZONS}
        for s in SEEDS_5
    }
    qz_5seed_sum = {h: {a: summarize_metrics(qz_5seed_mean[h][a]) for a in qz_arms} for h in HORIZONS}

    # 5-seed Clamp-Hijacking Audit for C1b_QuakeZero (5 seeds x 2 horizons x 249 seqs = 2,490 vectors)
    all_thetas_5seed = []
    for s_str in [str(s) for s in SEEDS_5]:
        for h in HORIZONS:
            all_thetas_5seed.extend([r["theta"] for r in per_seed_5[s_str][h]["C1b_QuakeZero"]])
    clamp_audit_c1b_5seed = audit_clamp_hijacking(all_thetas_5seed, hijack_frac_threshold=0.10)

    # 2. Merge 5-seed Operational Early-Hour Curve (1h..72h -> next 72h)
    op_curve_records = {lbl: {} for lbl in OP_LABELS}
    op_curve_summaries = {lbl: {} for lbl in OP_LABELS}
    for lbl in OP_LABELS:
        for base_arm in ["B0_STAI", "B0_Marginalized", "B1d_Laplace_STAI", "B1_NoBetaUpdate", "C2_QuakeZero_FaultEcho"]:
            op_curve_records[lbl][base_arm] = p1["op_curve_records"][lbl][base_arm]
            op_curve_summaries[lbl][base_arm] = summarize_metrics(op_curve_records[lbl][base_arm])

        # Exact 5-seed mean for C1b_QuakeZero: (3 * s5_3seed_mean + s404 + s505) / 5
        m3 = {r["seq_id"]: r for r in p1["op_curve_records"][lbl]["C1b_QuakeZero"]}
        m4 = {r["seq_id"]: r for r in qz_extra["op_curve_per_seed"]["404"][lbl]}
        m5 = {r["seq_id"]: r for r in qz_extra["op_curve_per_seed"]["505"][lbl]}
        merged_op = []
        for seq_id in sorted(m3.keys()):
            r3, r4, r5 = m3[seq_id], m4[seq_id], m5[seq_id]
            merged_op.append({
                "seq_id": seq_id,
                "region": r3["region"],
                "n_tgt": r3["n_tgt"],
                "ll_total": (3.0 * r3["ll_total"] + r4["ll_total"] + r5["ll_total"]) / 5.0,
                "ll_time": (3.0 * r3["ll_time"] + r4["ll_time"] + r5["ll_time"]) / 5.0,
                "ll_space": (3.0 * r3["ll_space"] + r4["ll_space"] + r5["ll_space"]) / 5.0,
                "ll_mag": (3.0 * r3["ll_mag"] + r4["ll_mag"] + r5["ll_mag"]) / 5.0,
                "lambda_obs": (3.0 * r3["lambda_obs"] + r4["lambda_obs"] + r5["lambda_obs"]) / 5.0,
            })
        op_curve_records[lbl]["C1b_QuakeZero"] = merged_op
        op_curve_summaries[lbl]["C1b_QuakeZero"] = summarize_metrics(merged_op)

        # Equal-protocol 5-seed NeuralTPP_RECAST on 1h..72h
        op_curve_records[lbl]["NeuralTPP_RECAST"] = ntpp["op_curve_records"][lbl]
        op_curve_summaries[lbl]["NeuralTPP_RECAST"] = ntpp["op_curve_summaries"][lbl]

        # Converged 11-parameter Empirical-Prior Laplace EB (EB11_emp) on 1h..72h (post-hoc)
        if eb11_conv is not None:
            op_curve_records[lbl]["EB11_emp"] = eb11_conv["op_records"][lbl]
            op_curve_summaries[lbl]["EB11_emp"] = summarize_metrics(eb11_conv["op_records"][lbl])
        elif csep_v2 is not None:
            op_curve_records[lbl]["EB11_emp"] = csep_v2["eb11_emp"]["op_records"][lbl]
            op_curve_summaries[lbl]["EB11_emp"] = summarize_metrics(csep_v2["eb11_emp"]["op_records"][lbl])

        # Post-hoc 5-seed BranchingSpatialNeuralTPP on 1h..72h
        if bntpp is not None:
            by_bn_op: dict[str, list[dict]] = {}
            for s_str in [str(s) for s in SEEDS_5]:
                for r in bntpp["op_curve_per_seed"][s_str][lbl]:
                    by_bn_op.setdefault(r["seq_id"], []).append(r)
            bn_op_mean = []
            for seq_id in sorted(by_bn_op.keys()):
                lst = by_bn_op[seq_id]
                r0 = lst[0]
                bn_op_mean.append({
                    "seq_id": seq_id,
                    "region": r0["region"],
                    "n_tgt": r0["n_tgt"],
                    "ll_total": float(np.mean([x["ll_total"] for x in lst])),
                    "ll_time": float(np.mean([x["ll_time"] for x in lst])),
                    "ll_space": float(np.mean([x["ll_space"] for x in lst])),
                    "ll_mag": float(np.mean([x["ll_mag"] for x in lst])),
                    "lambda_obs": float(np.mean([x["lambda_obs"] for x in lst])),
                })
            op_curve_records[lbl]["NeuralTPP_Branching"] = bn_op_mean
            op_curve_summaries[lbl]["NeuralTPP_Branching"] = summarize_metrics(bn_op_mean)

    # Paired bootstrap comparisons across all 6 operational cutoffs (1h..72h)
    op_curve_comparisons = {lbl: {} for lbl in OP_LABELS}
    op_comp_arms = ["B0_STAI", "B0_Marginalized", "B1d_Laplace_STAI", "B1_NoBetaUpdate", "EB11_emp", "NeuralTPP_RECAST", "NeuralTPP_Branching"]
    for lbl in OP_LABELS:
        for b_arm in op_comp_arms:
            if b_arm in op_curve_records[lbl]:
                op_curve_comparisons[lbl][f"vs_{b_arm}"] = sequence_cluster_bootstrap(
                    op_curve_records[lbl]["C1b_QuakeZero"], op_curve_records[lbl][b_arm]
                )
    # Exact Holm-Bonferroni step-down multiplicity correction across the 6 issue times
    for b_arm in op_comp_arms:
        ck = f"vs_{b_arm}"
        if all(ck in op_curve_comparisons[lbl] for lbl in OP_LABELS):
            raw_p = [(lbl, float(op_curve_comparisons[lbl][ck]["p_one_sided"])) for lbl in OP_LABELS]
            order = sorted(range(len(raw_p)), key=lambda i: raw_p[i][1])
            m = len(raw_p)
            running_max = 0.0
            for rank, idx_i in enumerate(order):
                adj = min(1.0, raw_p[idx_i][1] * (m - rank))
                running_max = max(running_max, adj)
                op_curve_comparisons[raw_p[idx_i][0]][ck]["p_holm_6"] = round(float(running_max), 4)

    # 3. Assemble ALL arm records on H1 & H2 for paired sequence-cluster bootstraps
    all_records = {}
    all_arm_summaries = {}
    for h in HORIZONS:
        all_records[h] = {}
        all_records[h].update(p0["records"][h])
        all_records[h]["C1b_QuakeZero"] = qz_5seed_mean[h]["C1b_QuakeZero"]
        all_records[h]["N0_WrongSeq_C1b"] = qz_5seed_mean[h]["N0_WrongSeq_C1b"]
        all_records[h]["C2_QuakeZero_FaultEcho"] = p1["records_3seed_mean"][h]["C2_QuakeZero_FaultEcho"]
        all_records[h]["N0_WrongSeq_C2"] = p1["records_3seed_mean"][h]["N0_WrongSeq_C2"]
        all_records[h]["NeuralTPP_RECAST"] = ntpp["records_5seed_mean"][h]
        if bntpp is not None:
            by_bn: dict[str, list[dict]] = {}
            for s_str in [str(s) for s in SEEDS_5]:
                for r in bntpp["records_per_seed"][s_str][h]:
                    by_bn.setdefault(r["seq_id"], []).append(r)
            bn_5seed_mean = []
            for seq_id in sorted(by_bn.keys()):
                lst = by_bn[seq_id]
                r0 = lst[0]
                bn_5seed_mean.append({
                    "seq_id": seq_id,
                    "region": r0["region"],
                    "n_tgt": r0["n_tgt"],
                    "ll_total": float(np.mean([x["ll_total"] for x in lst])),
                    "ll_time": float(np.mean([x["ll_time"] for x in lst])),
                    "ll_space": float(np.mean([x["ll_space"] for x in lst])),
                    "ll_mag": float(np.mean([x["ll_mag"] for x in lst])),
                    "lambda_obs": float(np.mean([x["lambda_obs"] for x in lst])),
                })
            all_records[h]["NeuralTPP_Branching"] = bn_5seed_mean

        if eb11_conv is not None:
            all_records[h]["EB11_emp"] = eb11_conv["records"][h]
            all_records[h]["EB11_emp_SD066"] = [
                {
                    "seq_id": r["seq_id"],
                    "region": r["region"],
                    "n_tgt": r["n_tgt"],
                    "ll_total": r["ll_total_sd066"],
                    "ll_time": r["ll_time_sd066"],
                    "ll_space": r["ll_space_sd066"],
                    "ll_mag": r["ll_mag_sd066"],
                    "lambda_obs": r["lambda_obs_sd066"],
                }
                for r in eb11_conv["records"][h]
            ]
        elif csep_v2 is not None:
            all_records[h]["EB11_emp"] = csep_v2["eb11_emp"]["records"][h]

        if csep_v2 is not None:
            # Replace KL-biased posterior-weighted component LLs with proper marginal predictive components
            for m_arm, m_recs in csep_v2["marginal_components"][h].items():
                if m_arm == "EB11_emp" and eb11_conv is not None:
                    continue  # eb11_conv already stores proper _marginal_lse components!
                if m_arm in all_records[h]:
                    m_by_id = {x["seq_id"]: x for x in m_recs}
                    updated = []
                    for r in all_records[h][m_arm]:
                        mr = m_by_id[r["seq_id"]]
                        nr = dict(r)
                        nr["ll_time"] = mr["ll_time"]
                        nr["ll_space"] = mr["ll_space"]
                        nr["ll_mag"] = mr["ll_mag"]
                        updated.append(nr)
                    all_records[h][m_arm] = updated

        all_arm_summaries[h] = {}
        for arm_name, recs in all_records[h].items():
            sm = summarize_metrics(recs)
            if arm_name == "C1b_QuakeZero":
                s_lls = [qz_per_seed_sum[str(s)][h]["C1b_QuakeZero"]["pooled_ll_per_ev"] for s in SEEDS_5]
                sm["n_seeds"] = 5
                sm["per_seed_pooled_ll"] = {str(s): round(v, 6) for s, v in zip(SEEDS_5, s_lls)}
                sm["seed_sd"] = float(np.std(s_lls, ddof=1))
            elif arm_name == "NeuralTPP_RECAST":
                s_lls = [ntpp["per_seed_summaries"][str(s)][h]["pooled_ll_per_ev"] for s in SEEDS_5]
                sm["n_seeds"] = 5
                sm["per_seed_pooled_ll"] = {str(s): round(v, 6) for s, v in zip(SEEDS_5, s_lls)}
                sm["seed_sd"] = float(np.std(s_lls, ddof=1))
            elif arm_name == "NeuralTPP_Branching" and bntpp is not None:
                s_lls = [summarize_metrics(bntpp["records_per_seed"][str(s)][h])["pooled_ll_per_ev"] for s in SEEDS_5]
                sm["n_seeds"] = 5
                sm["per_seed_pooled_ll"] = {str(s): round(v, 6) for s, v in zip(SEEDS_5, s_lls)}
                sm["seed_sd"] = float(np.std(s_lls, ddof=1))
            elif arm_name == "C2_QuakeZero_FaultEcho":
                s_lls = [p1["per_seed_summaries"][str(s)][h]["C2_QuakeZero_FaultEcho"]["pooled_ll_per_ev"] for s in [101, 202, 303]]
                sm["n_seeds"] = 3
                sm["per_seed_pooled_ll"] = {str(s): round(v, 6) for s, v in zip([101, 202, 303], s_lls)}
                sm["seed_sd"] = float(np.std(s_lls, ddof=1))
            all_arm_summaries[h][arm_name] = sm
        # Fail-closed exact target-event denominator parity across ALL arms
        ref_n = all_arm_summaries[h]["C1b_QuakeZero"]["n_tgt"]
        for arm_name, sm in all_arm_summaries[h].items():
            assert sm["n_tgt"] == ref_n, f"Denominator mismatch on {h} for {arm_name}: {sm['n_tgt']} != {ref_n}"

    # 4. Paired Sequence-Cluster Bootstraps (B=2,000) for C1b_QuakeZero (5-seed) vs ALL baselines + NeuralTPP_RECAST
    comp_bases = [
        "B0_NoSTAI",
        "B0_STAI",
        "B0_Marginalized",
        "B1a_Omi2P_NoSTAI",
        "B1b_Omi2P_STAI",
        "B1c_FullEB_STAI",
        "B1d_Laplace_STAI",
        "B1_NoBetaUpdate_MAP",
        "B1_NoBetaUpdate",
        "B2_OracleLocal_STAI",
        "B2_OracleLocal_EB",
        "NeuralTPP_RECAST",
        "C2_QuakeZero_FaultEcho",
        "N0_WrongSeq_C1b",
    ]
    if eb11_conv is not None or csep_v2 is not None:
        comp_bases.append("EB11_emp")
    if eb11_conv is not None:
        comp_bases.append("EB11_emp_SD066")
    if bntpp is not None:
        comp_bases.append("NeuralTPP_Branching")
    comparisons = {
        h: {"C1b_QuakeZero": {}, "NeuralTPP_RECAST": {}, "NeuralTPP_Branching": {}, "C2_QuakeZero_FaultEcho": {}}
        for h in HORIZONS
    }
    for h in HORIZONS:
        for b_arm in comp_bases:
            comparisons[h]["C1b_QuakeZero"][f"vs_{b_arm}"] = sequence_cluster_bootstrap(
                all_records[h]["C1b_QuakeZero"], all_records[h][b_arm]
            )
        # Also evaluate NeuralTPP arms vs classical baselines
        nt_bases = ["B0_STAI", "B0_Marginalized", "B1_NoBetaUpdate", "B1d_Laplace_STAI"] + (
            ["EB11_emp"] if (eb11_conv or csep_v2) else []
        )
        for b_arm in nt_bases:
            comparisons[h]["NeuralTPP_RECAST"][f"vs_{b_arm}"] = sequence_cluster_bootstrap(
                all_records[h]["NeuralTPP_RECAST"], all_records[h][b_arm]
            )
            if bntpp is not None:
                comparisons[h]["NeuralTPP_Branching"][f"vs_{b_arm}"] = sequence_cluster_bootstrap(
                    all_records[h]["NeuralTPP_Branching"], all_records[h][b_arm]
                )
        # Also evaluate Anisotropic Tip ablation (C2) vs QuakeZero & EB baselines directly for full provenance
        c2_bases = ["C1b_QuakeZero", "B1d_Laplace_STAI", "B1_NoBetaUpdate"] + (
            ["EB11_emp"] if (eb11_conv or csep_v2) else []
        )
        for b_arm in c2_bases:
            comparisons[h]["C2_QuakeZero_FaultEcho"][f"vs_{b_arm}"] = sequence_cluster_bootstrap(
                all_records[h]["C2_QuakeZero_FaultEcho"], all_records[h][b_arm]
            )

    # Fresh-3-region subset (Japan_USGS, Chile_EMSC, Turkey_Aegean_EMSC — strictly unseen during v1->v2 architecture design)
    fresh_3_regions = {"Japan_USGS", "Chile_EMSC", "Turkey_Aegean_EMSC"}
    fresh_3_comparisons = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        qz_f3 = [r for r in all_records[h]["C1b_QuakeZero"] if r["region"] in fresh_3_regions]
        for b_arm in ["B0_STAI", "B0_Marginalized", "B1d_Laplace_STAI", "B1_NoBetaUpdate", "EB11_emp", "NeuralTPP_RECAST", "NeuralTPP_Branching"]:
            if b_arm in all_records[h]:
                base_f3 = [r for r in all_records[h][b_arm] if r["region"] in fresh_3_regions]
                fresh_3_comparisons[h][f"vs_{b_arm}"] = sequence_cluster_bootstrap(qz_f3, base_f3)

    # Also compute per-seed paired bootstrap check for all 5 individual seeds of C1b vs B1_NoBetaUpdate, EB11_emp, & NeuralTPP_RECAST
    per_seed_checks = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        for s in SEEDS_5:
            s_str = str(s)
            vs_nb = sequence_cluster_bootstrap(per_seed_5[s_str][h]["C1b_QuakeZero"], all_records[h]["B1_NoBetaUpdate"])
            vs_nt = sequence_cluster_bootstrap(per_seed_5[s_str][h]["C1b_QuakeZero"], ntpp["records_per_seed"][s_str][h])
            entry = {
                "vs_B1_NoBetaUpdate_dLL": round(vs_nb["pooled_dLL"], 4),
                "vs_B1_NoBetaUpdate_p": round(vs_nb["p_one_sided"], 4),
                "vs_B1_NoBetaUpdate_pos_regions": f"{vs_nb['n_pos_regions']}/{vs_nb['n_regions']}",
                "vs_NeuralTPP_RECAST_dLL": round(vs_nt["pooled_dLL"], 4),
                "vs_NeuralTPP_RECAST_p": round(vs_nt["p_one_sided"], 4),
                "vs_NeuralTPP_RECAST_pos_regions": f"{vs_nt['n_pos_regions']}/{vs_nt['n_regions']}",
            }
            if csep_v2 is not None:
                vs_eb11 = sequence_cluster_bootstrap(per_seed_5[s_str][h]["C1b_QuakeZero"], all_records[h]["EB11_emp"])
                entry["vs_EB11_emp_dLL"] = round(vs_eb11["pooled_dLL"], 4)
                entry["vs_EB11_emp_p"] = round(vs_eb11["p_one_sided"], 4)
                entry["vs_EB11_emp_eq_dLL"] = round(vs_eb11["eq_reg_dLL"], 4)
                entry["vs_EB11_emp_pos_regions"] = f"{vs_eb11['n_pos_regions']}/{vs_eb11['n_regions']}"
            per_seed_checks[h][s_str] = entry

    # 5. Merge 1,000-Sim Zero-Drop CSEP (using corrected fixed-simulator suite when present)
    def _summarize_csep_list(sub: list[dict], grid_key: str | None = None) -> dict:
        def _g(o: dict) -> dict:
            return o[grid_key] if (grid_key is not None and grid_key in o) else o

        by_r: dict[str, list[dict]] = {}
        for o in sub:
            by_r.setdefault(o["region"], []).append(o)
        sub_act = [o for o in sub if o["n_obs"] >= 5]
        sub_big = [o for o in sub if o["n_obs"] >= 50]
        tot_obs = sum(o["n_obs"] for o in sub)
        tot_exp = sum(o["exp_N"] for o in sub)
        big_obs = sum(o["n_obs"] for o in sub_big)
        big_exp = sum(o["exp_N"] for o in sub_big)
        med_act = float(np.median([o["exp_N"] / float(o["n_obs"]) for o in sub_act])) if sub_act else 0.0
        has_sm = bool(sub) and ("L_sm_pass" in _g(sub[0]))
        out_s = {
            "n_seqs": len(sub),
            "n_active_ge5": len(sub_act),
            "n_big_ge50": len(sub_big),
            "n_sims": 1000,
            "post_pred": bool(sub[0].get("post_pred", True)) if sub else True,
            "n_obs_dropped_inf": int(sum(o["n_obs_dropped_inf"] for o in sub)),
            "N_pass": float(np.mean([_g(o)["N_pass"] for o in sub])),
            "S_pass": float(np.mean([_g(o)["S_pass"] for o in sub])),
            "M_pass": float(np.mean([_g(o)["M_pass"] for o in sub])),
            "L_pass": float(np.mean([_g(o)["L_pass"] for o in sub])),
            "combined_4test": float(np.mean([_g(o)["pass_rate_4"] for o in sub])),
            "all4_pass": float(
                np.mean([
                    bool(_g(o)["N_pass"]) and bool(_g(o)["S_pass"]) and bool(_g(o)["M_pass"]) and bool(_g(o)["L_pass"])
                    for o in sub
                ])
            ),
            "active_ge5_N_pass": float(np.mean([_g(o)["N_pass"] for o in sub_act])) if sub_act else 0.0,
            "active_ge5_S_pass": float(np.mean([_g(o)["S_pass"] for o in sub_act])) if sub_act else 0.0,
            "active_ge5_M_pass": float(np.mean([_g(o)["M_pass"] for o in sub_act])) if sub_act else 0.0,
            "active_ge5_L_pass": float(np.mean([_g(o)["L_pass"] for o in sub_act])) if sub_act else 0.0,
            "active_ge5_combined_4test": float(np.mean([_g(o)["pass_rate_4"] for o in sub_act])) if sub_act else 0.0,
            "active_ge5_all4_pass": float(
                np.mean([
                    bool(_g(o)["N_pass"]) and bool(_g(o)["S_pass"]) and bool(_g(o)["M_pass"]) and bool(_g(o)["L_pass"])
                    for o in sub_act
                ])
            ) if sub_act else 0.0,
            "sum_exp_N_over_obs": round(float(tot_exp / max(tot_obs, 1)), 4),
            "median_active_exp_N_over_obs": round(med_act, 4),
            "big50_exp_N_over_obs": round(float(big_exp / max(big_obs, 1)), 4) if sub_big else 0.0,
            "frac_supercritical_mean": round(float(np.mean([o.get("frac_supercritical", 0.0) for o in sub])), 4),
            "frac_br_ge_2_mean": round(float(np.mean([o.get("frac_br_ge_2", 0.0) for o in sub])), 4),
            "frac_br_ge_5_mean": round(float(np.mean([o.get("frac_br_ge_5", 0.0) for o in sub])), 4),
            "total_runaway_sims": int(sum(o.get("n_runaway_sims", 0) for o in sub)),
            "per_region_4test_pct": {
                r: round(float(np.mean([_g(x)["pass_rate_4"] for x in lst])) * 100.0, 2)
                for r, lst in sorted(by_r.items())
            },
        }
        if has_sm:
            out_s["L_sm_pass"] = float(np.mean([_g(o)["L_sm_pass"] for o in sub]))
            out_s["combined_4test_sm"] = float(np.mean([_g(o)["pass_rate_4_sm"] for o in sub]))
            out_s["all4_sm_pass"] = float(np.mean([_g(o)["all4_sm_pass"] for o in sub]))
        return out_s

    csep_summary = {h: {} for h in HORIZONS}
    if csep_v2 is not None:
        csep_per_seq = list(ntpp_csep["per_sequence"])
        for h in HORIZONS:
            for arm_k, lst in csep_v2["fixed_csep_1000"][h].items():
                csep_per_seq.extend(lst)
                csep_summary[h][arm_k] = _summarize_csep_list(lst)
            csep_summary[h]["NeuralTPP_RECAST"] = _summarize_csep_list(
                [o for o in ntpp_csep["per_sequence"] if o["horizon"] == h]
            )
        csep_cand_arm = "C1b_QuakeZero_5SeedMixture"
    else:
        csep_per_seq = list(csep_s5["per_sequence"]) + list(ntpp_csep["per_sequence"])
        if qz_5seed_csep is not None:
            csep_per_seq.extend(qz_5seed_csep["per_sequence"])
        for h in HORIZONS:
            csep_summary[h].update(csep_s5["summary"][h])
            csep_summary[h]["NeuralTPP_RECAST"] = ntpp_csep["summary"][h]
            if qz_5seed_csep is not None:
                csep_summary[h]["C1b_QuakeZero_5SeedMean"] = qz_5seed_csep["summary"][h]
        csep_cand_arm = "C1b_QuakeZero_5SeedMean" if qz_5seed_csep is not None else "C1b_QuakeZero"

    csep_paired_summary = {h: {"grid_12": {}, "grid_30": {}} for h in HORIZONS}
    if csep_paired is not None:
        for h in HORIZONS:
            for arm_k, lst in csep_paired["csep_results"][h].items():
                csep_paired_summary[h]["grid_12"][arm_k] = _summarize_csep_list(lst)
                csep_paired_summary[h]["grid_30"][arm_k] = _summarize_csep_list(lst, grid_key="grid_30")
            if bntpp is not None:
                bn_lst = bntpp["csep_results"][h]
                csep_paired_summary[h]["grid_12"]["NeuralTPP_Branching"] = _summarize_csep_list(bn_lst)
                csep_paired_summary[h]["grid_30"]["NeuralTPP_Branching"] = _summarize_csep_list(bn_lst, grid_key="grid_30")
            if eb_ctrl_csep is not None:
                for arm_k, lst in eb_ctrl_csep["csep_results"][h].items():
                    csep_paired_summary[h]["grid_12"][arm_k] = _summarize_csep_list(lst)
                    csep_paired_summary[h]["grid_30"][arm_k] = _summarize_csep_list(lst, grid_key="grid_30")
            # Expose post-hoc paired arms inside main csep_summary for tables (keeping frozen primary arms untouched for gate_eval)
            for arm_k in ["EB11_emp_Conv", "EB11_emp_Conv_SD066", "EB11_MAP_ZeroCov", "EB11_MAP_QZSigma", "EB11_emp_Conv_Subcrit"]:
                if arm_k in csep_paired_summary[h]["grid_12"]:
                    csep_summary[h][arm_k] = csep_paired_summary[h]["grid_12"][arm_k]
            if "NeuralTPP_Branching" in csep_paired_summary[h]["grid_12"]:
                csep_summary[h]["NeuralTPP_Branching"] = csep_paired_summary[h]["grid_12"]["NeuralTPP_Branching"]

    csep_comparisons = {h: {} for h in HORIZONS}
    csep_base_arms = ["B0_STAI", "B0_Marginalized", "B1c_FullEB_STAI", "B1d_Laplace_STAI", "B1_NoBetaUpdate", "NeuralTPP_RECAST"]
    if csep_v2 is not None:
        csep_base_arms.extend(["EB11_emp", "EB11_emp_Subcrit"])
    for h in HORIZONS:
        csep_comparisons[h][csep_cand_arm] = {}
        csep_comparisons[h]["C1b_QuakeZero"] = {}
        for b_arm in csep_base_arms:
            csep_comparisons[h]["C1b_QuakeZero"][f"vs_{b_arm}"] = csep_cluster_bootstrap(csep_per_seq, h, "C1b_QuakeZero", b_arm)
            if csep_cand_arm != "C1b_QuakeZero":
                csep_comparisons[h][csep_cand_arm][f"vs_{b_arm}"] = csep_cluster_bootstrap(csep_per_seq, h, csep_cand_arm, b_arm)
        if csep_cand_arm != "C1b_QuakeZero":
            csep_comparisons[h][csep_cand_arm]["vs_C1b_QuakeZero_seed101"] = csep_cluster_bootstrap(
                csep_per_seq, h, csep_cand_arm, "C1b_QuakeZero"
            )

    csep_paired_comparisons = {h: {"grid_12": {}, "grid_30": {}} for h in HORIZONS}
    if csep_paired is not None:
        paired_per_seq = []
        for h in HORIZONS:
            for arm_k, lst in csep_paired["csep_results"][h].items():
                for o in lst:
                    row = dict(o)
                    row["horizon"] = h
                    row["arm"] = arm_k
                    paired_per_seq.append(row)
            if bntpp is not None:
                for o in bntpp["csep_results"][h]:
                    row = dict(o)
                    row["horizon"] = h
                    row["arm"] = "NeuralTPP_Branching"
                    paired_per_seq.append(row)
            if eb_ctrl_csep is not None:
                for arm_k, lst in eb_ctrl_csep["csep_results"][h].items():
                    for o in lst:
                        row = dict(o)
                        row["horizon"] = h
                        row["arm"] = arm_k
                        paired_per_seq.append(row)
        paired_bases = [
            "EB11_emp_Conv",
            "EB11_emp_Conv_SD066",
            "EB11_emp_Conv_Subcrit",
            "B1d_Laplace_STAI",
            "B0_Marginalized",
        ]
        if eb_ctrl_csep is not None:
            paired_bases.extend(["EB11_MAP_ZeroCov", "EB11_MAP_QZSigma"])
        if bntpp is not None:
            paired_bases.append("NeuralTPP_Branching")
        for h in HORIZONS:
            for g_lbl, g_key in [("grid_12", None), ("grid_30", "grid_30")]:
                for b_arm in paired_bases:
                    csep_paired_comparisons[h][g_lbl][f"vs_{b_arm}"] = {
                        "mean_pass": csep_cluster_bootstrap(
                            paired_per_seq, h, "C1b_QuakeZero_5SeedMixture", b_arm, metric="pass_rate_4", grid_key=g_key
                        ),
                        "all4_pass": csep_cluster_bootstrap(
                            paired_per_seq, h, "C1b_QuakeZero_5SeedMixture", b_arm, metric="all4_pass", grid_key=g_key
                        ),
                    }

    # 6. Evaluate internally frozen criteria in evaluation_criteria.json (G0, G1, G2, G3)
    thr = criteria["gates"]
    g0_p0 = p0["g0_integrity"]
    max_lam_err = max(
        [g0_p0["max_lambda_err"]]
        + [abs(c["lambda_ratio"] - 1.0) for c in p1["g0_candidate_checks"]]
        + [abs(c["lambda_ratio"] - 1.0) for c in qz_extra["g0_checks"]]
    )
    max_sp_err = max(
        [g0_p0["max_spatial_err"]]
        + [abs(c["spatial_2d_integral"] - 1.0) for c in p1["g0_candidate_checks"]]
        + [abs(c["spatial_2d_integral"] - 1.0) for c in qz_extra["g0_checks"]]
    )
    n0_ok = all(
        (comparisons[h]["C1b_QuakeZero"]["vs_N0_WrongSeq_C1b"]["pooled_dLL"] > 0.0)
        and (comparisons[h]["C1b_QuakeZero"]["vs_N0_WrongSeq_C1b"]["p_one_sided"] <= thr["g0_null_p_max"])
        for h in HORIZONS
    )
    g0_pass = bool(
        (max_lam_err < thr["g0_max_lam_err"])
        and (max_sp_err < thr["g0_max_sp_err"])
        and (g0_p0["n_overlaps"] == 0)
        and (clamp_audit_c1b_5seed["n_hijacked_params"] == 0)
        and n0_ok
    )

    g1_details = {}
    for h in HORIZONS:
        g1_details[h] = {}
        for b_arm in criteria["mandatory_baselines_g1"]:
            c = comparisons[h]["C1b_QuakeZero"][f"vs_{b_arm}"]
            min_pos = thr["g1_min_pos_regions_vs_b0_marg"] if b_arm == "B0_Marginalized" else thr["g1_min_pos_regions"]
            ok = bool(
                (c["pooled_dLL"] >= thr["g1_min_delta_nats"])
                and (c["p_one_sided"] <= thr["g1_p_max"])
                and (c["n_pos_regions"] >= min_pos)
                and (c["lso_dLL"] >= thr["g1_min_lso_nats"])
            )
            g1_details[h][b_arm] = {
                "dLL": round(c["pooled_dLL"], 4),
                "p": round(c["p_one_sided"], 4),
                "pos_regions": f"{c['n_pos_regions']}/{c['n_regions']}",
                "lso_dLL": round(c["lso_dLL"], 4),
                "pass": ok,
            }
    g1_pass = all(v["pass"] for h in HORIZONS for v in g1_details[h].values())

    g2_details = {}
    for h in HORIZONS:
        cc = csep_summary[h][csep_cand_arm]
        drop_ok = (cc["n_obs_dropped_inf"] == 0) and (csep_summary[h]["C1b_QuakeZero"]["n_obs_dropped_inf"] == 0)
        diff_b0 = (cc["combined_4test"] - csep_summary[h]["B0_STAI"]["combined_4test"]) * 100.0
        ok_b0 = diff_b0 > 0.0
        sub_b1 = {}
        for b1_arm in ["B1d_Laplace_STAI", "B1_NoBetaUpdate"]:
            diff_b1 = (cc["combined_4test"] - csep_summary[h][b1_arm]["combined_4test"]) * 100.0
            ll_gain = comparisons[h]["C1b_QuakeZero"][f"vs_{b1_arm}"]["pooled_dLL"]
            beats_csep = diff_b1 >= 0.0
            noninf_ok = (diff_b1 >= -thr["g2_noninferior_margin_pp"]) and (ll_gain >= thr["g2_noninferior_requires_ll_gain_nats"])
            sub_b1[b1_arm] = {
                "cand_pct": round(cc["combined_4test"] * 100.0, 2),
                "base_pct": round(csep_summary[h][b1_arm]["combined_4test"] * 100.0, 2),
                "diff_pp": round(diff_b1, 2),
                "ll_gain_nats": round(ll_gain, 4),
                "pass": bool(beats_csep or noninf_ok),
            }
        g2_details[h] = {
            "evaluated_csep_arm": csep_cand_arm,
            "n_obs_dropped_inf": cc["n_obs_dropped_inf"],
            "vs_B0_STAI_diff_pp": round(diff_b0, 2),
            "ok_b0": bool(ok_b0),
            "vs_B1_postpred": sub_b1,
            "pass": bool(drop_ok and ok_b0 and all(x["pass"] for x in sub_b1.values())),
        }
    g2_pass = all(g2_details[h]["pass"] for h in HORIZONS)

    g3_details = {}
    for h in HORIZONS:
        c_nt = comparisons[h]["C1b_QuakeZero"]["vs_NeuralTPP_RECAST"]
        nt_drop = csep_summary[h]["NeuralTPP_RECAST"]["n_obs_dropped_inf"]
        csep_diff_nt = (csep_summary[h][csep_cand_arm]["combined_4test"] - csep_summary[h]["NeuralTPP_RECAST"]["combined_4test"]) * 100.0
        ok_nt = bool(
            (c_nt["pooled_dLL"] >= thr["g3_neural_rival_min_delta_nats"])
            and (c_nt["p_one_sided"] <= thr["g3_neural_rival_p_max"])
            and (nt_drop == 0)
        )
        g3_details[h] = {
            "dLL_vs_NeuralTPP": round(c_nt["pooled_dLL"], 4),
            "p_vs_NeuralTPP": round(c_nt["p_one_sided"], 4),
            "pos_regions": f"{c_nt['n_pos_regions']}/{c_nt['n_regions']}",
            "lso_dLL": round(c_nt["lso_dLL"], 4),
            "csep_cand_pct": round(csep_summary[h][csep_cand_arm]["combined_4test"] * 100.0, 2),
            "csep_ntpp_pct": round(csep_summary[h]["NeuralTPP_RECAST"]["combined_4test"] * 100.0, 2),
            "csep_diff_pp": round(csep_diff_nt, 2),
            "ntpp_n_obs_dropped_inf": nt_drop,
            "pass": ok_nt,
        }
    g3_pass = all(g3_details[h]["pass"] for h in HORIZONS)

    verdict = "PASS" if (g0_pass and g1_pass and g2_pass and g3_pass) else "KILL"

    # Volcanic stress test paired bootstraps
    volc_boot = {}
    vr = volc["records"]
    volc_horizons_out = {h: dict(volc["horizons"][h]) for h in HORIZONS}
    for h in HORIZONS:
        volc_boot[h] = {}
        for b_arm in ["B0_STAI", "B0_Marginalized", "B1d_Laplace_STAI", "B1_NoBetaUpdate"]:
            volc_boot[h][f"vs_{b_arm}"] = sequence_cluster_bootstrap(vr[h]["C1b_QuakeZero_ZeroShot"], vr[h][b_arm])
        if eb11_conv is not None:
            v_eb11_recs = eb11_conv["volcanic_records"][h]
            reg_map = {r["seq_id"]: r["region"] for r in vr[h]["B0_STAI"]}
            v_eb11_full = [{**r, "region": reg_map[r["seq_id"]]} for r in v_eb11_recs]
            volc_horizons_out[h]["EB11_emp"] = summarize_metrics(v_eb11_full)
            volc_boot[h]["vs_EB11_emp"] = sequence_cluster_bootstrap(vr[h]["C1b_QuakeZero_ZeroShot"], v_eb11_full)
        elif csep_v2 is not None:
            v_eb11_recs = csep_v2["eb11_emp"]["volcanic_records"][h]
            reg_map = {r["seq_id"]: r["region"] for r in vr[h]["B0_STAI"]}
            v_eb11_full = [{**r, "region": reg_map[r["seq_id"]]} for r in v_eb11_recs]
            volc_horizons_out[h]["EB11_emp"] = summarize_metrics(v_eb11_full)
            volc_boot[h]["vs_EB11_emp"] = sequence_cluster_bootstrap(vr[h]["C1b_QuakeZero_ZeroShot"], v_eb11_full)

    # Save compact canonical report (backing EVERY table, figure, and prose number in manuscript.tex!)
    # Also save compact per-sequence posterior atlas records for Figure 3 (H1 C1b 5-seed mean thetas + volcanic thetas)
    atlas_tectonic = [
        {
            "seq_id": r["seq_id"],
            "region": r["region"],
            "n_tgt": r["n_tgt"],
            "theta": r["theta_5seed_mean"],
            "sigma": r["sigma_5seed_mean"],
        }
        for r in qz_5seed_mean["H1_6h_72h"]["C1b_QuakeZero"]
    ]
    atlas_volcanic = [
        {
            "seq_id": r["seq_id"],
            "region": r["region"],
            "n_tgt": r["n_tgt"],
            "theta": r["theta"],
        }
        for r in vr["H1_6h_72h"]["C1b_QuakeZero_ZeroShot"]
    ]

    # QuakeZero 5-seed posterior SD summary (for exact comparison against EB11_emp SD ceiling 0.66)
    qz_sd_summary = {}
    for h in HORIZONS:
        sig_mat = np.array([r["sigma_5seed_mean"] for r in qz_5seed_mean[h]["C1b_QuakeZero"]], dtype=np.float64)
        per_param_med = np.median(sig_mat, axis=0)
        seq_max = np.max(sig_mat, axis=1)
        qz_sd_summary[h] = {
            "per_param_median_min": round(float(np.min(per_param_med)), 4),
            "per_param_median_max": round(float(np.max(per_param_med)), 4),
            "per_param_medians": [round(float(v), 4) for v in per_param_med],
            "per_seq_max_sd_median": round(float(np.median(seq_max)), 4),
            "per_seq_max_sd_p95": round(float(np.percentile(seq_max, 95)), 4),
            "per_seq_max_sd_max": round(float(np.max(seq_max)), 4),
        }

    report = {
        "protocol_id": criteria["protocol_id"],
        "verdict": verdict,
        "gate_eval": {
            "G0_pass": g0_pass,
            "G0_details": {
                "max_lam_err": max_lam_err,
                "max_sp_err": max_sp_err,
                "n_overlaps": g0_p0["n_overlaps"],
                "numpy_torch_pole_parity": g0_p0["max_pole_diff"],
                "n_clamp_hijacked_5seed": clamp_audit_c1b_5seed["n_hijacked_params"],
                "n_vectors_audited_5seed": clamp_audit_c1b_5seed["n_vectors_audited"],
                "n0_ok": n0_ok,
            },
            "G1_pass": g1_pass,
            "G1_details": g1_details,
            "G2_pass": g2_pass,
            "G2_details": g2_details,
            "G3_pass": g3_pass,
            "G3_details": g3_details,
        },
        "provenance": {
            "benchmark_meta": qz_extra["meta"],
            "upstream_sha256_16": {
                "global_baselines.json": _sha16(p0_path),
                "three_seed_fortify.json": _sha16(p1_path),
                "csep_reference.json": _sha16(csep_path),
                "volcanic_reference.json": _sha16(volc_path),
            },
            "socal_seed101_parity": parity["socal_seed101_parity"],
            "hp_by_region_quakezero": p1["hp_by_region"],
            "hp_by_region_neural_tpp": ntpp["hp_by_region"],
        },
        "latency": {
            "quakezero_primary_host": qz_extra["latency_info"],
            "neural_tpp_primary_host": ntpp["latency_info"],
            "quakezero_initial_reference": p1["latency_info"],
            "end_to_end_same_host": csep_v2["end_to_end_latency"] if csep_v2 is not None else None,
            "branching_ntpp_cpu_1thread": bntpp["latency_cpu_1thread"] if bntpp is not None else None,
            "same_host_cpu_1thread": cpu_lat,
        },
        "diagnostics": {
            "eb11_emp_scales": eb11_conv["scales"] if eb11_conv is not None else (csep_v2["eb11_emp"]["scales"] if csep_v2 is not None else None),
            "eb11_emp_op_scales": eb11_conv["op_scales"] if eb11_conv is not None else (csep_v2["eb11_emp"]["op_scales"] if csep_v2 is not None else None),
            "eb11_emp_convergence": eb11_conv["convergence_stats"] if eb11_conv is not None else None,
            "qz_posterior_sd_summary": qz_sd_summary,
            "stai_ablation": eb11_conv["stai_ablation_5seed"] if eb11_conv is not None else (csep_v2["stai_ablation"] if csep_v2 is not None else None),
            "stai_ablation_legacy_s101": csep_v2["stai_ablation"] if csep_v2 is not None else None,
            "r2_vs_dr_leakage": csep_v2["r2_vs_dr_leakage"] if csep_v2 is not None else None,
            "simulator_fixes": csep_v2["meta"]["simulator_fixes"] if csep_v2 is not None else None,
            "branching_ntpp_hp": bntpp["hp_by_region"] if bntpp is not None else None,
            "branching_ntpp_n_params": bntpp["meta"]["n_params"] if bntpp is not None else None,
        },
        "arm_summaries": all_arm_summaries,
        "comparisons": comparisons,
        "fresh_3_comparisons": fresh_3_comparisons,
        "per_seed_checks": per_seed_checks,
        "csep_summary": csep_summary,
        "csep_paired_summary": csep_paired_summary,
        "csep_comparisons": csep_comparisons,
        "csep_paired_comparisons": csep_paired_comparisons,
        "op_curve_summaries": op_curve_summaries,
        "op_curve_comparisons": op_curve_comparisons,
        "clamp_audit_c1b_5seed": clamp_audit_c1b_5seed,
        "volcanic_zeroshot": {
            "n_swarms": volc["n_swarms"],
            "horizons": volc_horizons_out,
            "bootstraps": volc_boot,
        },
        "posterior_atlas_h1": {
            "tectonic": atlas_tectonic,
            "volcanic": atlas_volcanic,
        },
    }

    out_path = RESULTS_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(report, indent=2))

    print("\n================================================================")
    print(f"BENCHMARK EVALUATION VERDICT (5 SEEDS + NEURAL TPP): {verdict}")
    print(f"  G0={g0_pass} | G1={g1_pass} | G2={g2_pass} | G3={g3_pass}")
    for h in HORIZONS:
        c1 = all_arm_summaries[h]["C1b_QuakeZero"]
        nt = all_arm_summaries[h]["NeuralTPP_RECAST"]
        nb = all_arm_summaries[h]["B1_NoBetaUpdate"]
        bm = all_arm_summaries[h]["B0_Marginalized"]
        print(
            f"  [{h}] QuakeZero(5s)={c1['pooled_ll_per_ev']:+.4f}±{c1['seed_sd']:.4f} | "
            f"B1_NoBeta={nb['pooled_ll_per_ev']:+.4f} | B0_Marg={bm['pooled_ll_per_ev']:+.4f} | "
            f"NeuralTPP(5s)={nt['pooled_ll_per_ev']:+.4f}±{nt['seed_sd']:.4f}"
        )
        print(
            f"        CSEP(1000): QZ_5s={csep_summary[h][csep_cand_arm]['combined_4test']*100:.2f}% "
            f"| QZ_101={csep_summary[h]['C1b_QuakeZero']['combined_4test']*100:.2f}% "
            f"| B1d={csep_summary[h]['B1d_Laplace_STAI']['combined_4test']*100:.2f}% "
            f"| B1_NoBeta={csep_summary[h]['B1_NoBetaUpdate']['combined_4test']*100:.2f}% "
            f"| NeuralTPP={csep_summary[h]['NeuralTPP_RECAST']['combined_4test']*100:.2f}%"
        )
    print("================================================================")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
