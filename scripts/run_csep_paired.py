#!/usr/bin/env python3
"""Post-hoc paired CSEP & converged 11-parameter EB CPU runner:
1. Converged EB11_emp (max_iter=200, tol=1e-6, delta_clip=6.0) with full R_train
   region-balanced scale tuning across all 8 LORO folds (H1, H2, 1h..72h, volcanic)
   and complete convergence / bound-hit diagnostics.
2. Exact 5-seed QuakeZero STAI counterfactual ablation (matching Table 1 estimator).
3. Paired 12x12 (25 km) & 30x30 (10 km) 1,000-sim Zero-Drop CSEP with joint
   space-magnitude L-test and branching-ratio tail quantiles for 6 arms:
     - C1b_QuakeZero_5SeedMixture
     - EB11_emp_Conv (unconstrained)
     - EB11_emp_Conv_SD066 (SD-capped Laplace covariance <= 0.66)
     - EB11_emp_Conv_Subcrit (strict 0%-supercritical projection)
     - B1d_Laplace_STAI
     - B0_Marginalized
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from quakezero.baselines import (
    IDX_EB11,
    IDX_FULLEB,
    cap_covariance_marginal_sd,
    eval_eb11_predictive_ll,
    fit_sequence_eb_map,
)
from quakezero.dataset import load_all_sequences, load_volcanic_sequences
from quakezero.etas_core import simulate_sequence_csep
from quakezero.model import eval_amortized_npe_predictive

HORIZONS = {
    "H1_6h_72h": (0.25, 3.0),
    "H2_24h_7d": (1.0, 7.0),
}
OP_CURVE_T_CTX = [
    ("1h", 1.0 / 24.0),
    ("3h", 3.0 / 24.0),
    ("6h", 6.0 / 24.0),
    ("12h", 12.0 / 24.0),
    ("24h", 1.0),
    ("72h", 3.0),
]
SCALES_14 = [
    0.0078125, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5,
    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
]

_WORKER_SEQS: dict[str, dict] = {}
_WORKER_SEQ_NP: dict[str, dict] = {}


def _seq_to_np(seq: dict) -> dict:
    return {
        "seq_id": seq["seq_id"],
        "region": seq["region"],
        "radius_km": float(seq["radius_km"]),
        "mu_pre_day": float(seq["mu_pre_day"]),
        "t_days": seq["t_days_np"],
        "xy_km": seq["xy_km_np"],
        "dm": seq["dm_np"],
        "pre_bg_xy": seq["pre_bg_xy"],
    }


def _init_worker(data_dir_str: str):
    global _WORKER_SEQS, _WORKER_SEQ_NP
    torch.set_num_threads(1)
    seqs = load_all_sequences(Path(data_dir_str))
    _WORKER_SEQS = {s["seq_id"]: s for s in seqs}
    _WORKER_SEQ_NP = {s["seq_id"]: _seq_to_np(s) for s in seqs}


def _eval_scale_task(task: tuple) -> tuple:
    """Evaluate one (r_test, key_name, sc) cell on ALL R_train sequences with region-balanced weighting."""
    kind, key_name, r_test, t_ctx, t_end, sc, th_list, sg_list, train_ids, max_iter, tol_grad, d_clip = task
    torch.set_num_threads(1)
    th0 = torch.tensor(th_list, dtype=torch.float64)
    sg0 = torch.tensor(sg_list, dtype=torch.float64)
    base_prec = 1.0 / torch.clamp(sg0, min=0.05) ** 2
    prec = base_prec * sc
    beta_sig = float(sg0[11].item())

    by_reg: dict[str, list[dict]] = {}
    for sid in train_ids:
        s = _WORKER_SEQS[sid]
        by_reg.setdefault(s["region"], []).append(s)

    reg_scores = []
    for r_name, r_seqs in sorted(by_reg.items()):
        tot_ll, tot_n = 0.0, 0
        for s in r_seqs:
            th_map, cov_sub = fit_sequence_eb_map(
                s, th0, prec, IDX_EB11, t_ctx,
                use_stai=True, compute_hessian=True,
                max_iter=max_iter, tolerance_grad=tol_grad, delta_clip=d_clip,
            )
            res = eval_eb11_predictive_ll(
                s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end,
                use_stai=True, n_draws=16, seed=123,
            )
            tot_ll += res["ll_total"]
            tot_n += res["n_tgt"]
        if tot_n > 0:
            reg_scores.append(tot_ll / float(tot_n))
    score = float(np.mean(reg_scores)) if reg_scores else -1e18
    return (kind, key_name, r_test, sc, score)


def _fit_test_seq_task(task: tuple) -> dict:
    """Fit converged EB11_emp on one held-out test sequence + evaluate raw & SD<=0.66 predictive LL."""
    kind, key_name, sid, t_ctx, t_end, sc, th_list, sg_list, max_iter, tol_grad, d_clip = task
    torch.set_num_threads(1)
    s = _WORKER_SEQS[sid]
    th0 = torch.tensor(th_list, dtype=torch.float64)
    sg0 = torch.tensor(sg_list, dtype=torch.float64)
    prec = (1.0 / torch.clamp(sg0, min=0.05) ** 2) * sc
    beta_sig = float(sg0[11].item())

    th_map, cov_sub, diag = fit_sequence_eb_map(
        s, th0, prec, IDX_EB11, t_ctx,
        use_stai=True, compute_hessian=True,
        max_iter=max_iter, tolerance_grad=tol_grad, delta_clip=d_clip,
        return_diagnostics=True,
    )
    res_raw = eval_eb11_predictive_ll(
        s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end,
        use_stai=True, n_draws=16, seed=123,
    )
    cov_cap = cap_covariance_marginal_sd(cov_sub, max_sd=0.66)
    res_cap = eval_eb11_predictive_ll(
        s, th_map, cov_cap, IDX_EB11, min(beta_sig, 0.66), t_ctx, t_end,
        use_stai=True, n_draws=16, seed=123,
    )
    rec = {
        "seq_id": s["seq_id"],
        "region": s["region"],
        "n_tgt": int(res_raw["n_tgt"]),
        "ll_total": float(res_raw["ll_total"]),
        "ll_time": float(res_raw["ll_time"]),
        "ll_space": float(res_raw["ll_space"]),
        "ll_mag": float(res_raw["ll_mag"]),
        "ll_time_wpost": float(res_raw["ll_time_wpost"]),
        "ll_space_wpost": float(res_raw["ll_space_wpost"]),
        "ll_mag_wpost": float(res_raw["ll_mag_wpost"]),
        "lambda_obs": float(res_raw["lambda_obs"]),
        "ll_total_sd066": float(res_cap["ll_total"]),
        "ll_time_sd066": float(res_cap["ll_time"]),
        "ll_space_sd066": float(res_cap["ll_space"]),
        "ll_mag_sd066": float(res_cap["ll_mag"]),
        "lambda_obs_sd066": float(res_cap["lambda_obs"]),
        "diag": diag,
    }
    param_pack = None
    if kind == "horizon":
        param_pack = {
            "theta_map": th_map.tolist(),
            "cov_sub": cov_sub.tolist(),
            "beta_sig": beta_sig,
        }
    return {
        "kind": kind,
        "key_name": key_name,
        "seq_id": sid,
        "rec": rec,
        "param_pack": param_pack,
    }


def _csep_worker(task: tuple) -> dict:
    h_name, arm_name, sid, t_ctx, t_end, kwargs = task
    torch.set_num_threads(1)
    seq_np = _WORKER_SEQ_NP[sid]
    out = simulate_sequence_csep(seq_np, t_start=t_ctx, t_end=t_end, **kwargs)
    out["horizon"] = h_name
    out["arm"] = arm_name
    out["seq_id"] = sid
    out["region"] = seq_np["region"]
    return out


def _summarize_convergence(recs: list[dict]) -> dict:
    gs = np.array([r["diag"]["grad_norm"] for r in recs], dtype=np.float64)
    ev = np.array([r["diag"]["n_closure_evals"] for r in recs], dtype=np.float64)
    db = np.array([1.0 if r["diag"]["delta_bound_hit"] else 0.0 for r in recs], dtype=np.float64)
    hf = np.array([1.0 if r["diag"]["hess_floor_hit"] else 0.0 for r in recs], dtype=np.float64)
    msd = np.array([r["diag"]["max_sd"] for r in recs], dtype=np.float64)
    return {
        "n_fits": int(len(recs)),
        "frac_grad_gt_1e-2": round(float(np.mean(gs > 1e-2)), 4),
        "frac_grad_gt_1e-4": round(float(np.mean(gs > 1e-4)), 4),
        "frac_grad_gt_1e-5": round(float(np.mean(gs > 1e-5)), 4),
        "grad_norm_p50": float(np.median(gs)),
        "grad_norm_p95": float(np.percentile(gs, 95)),
        "grad_norm_max": float(np.max(gs)),
        "closure_evals_p50": float(np.median(ev)),
        "closure_evals_p95": float(np.percentile(ev, 95)),
        "frac_delta_bound_hit": round(float(np.mean(db)), 4),
        "frac_hess_floor_hit": round(float(np.mean(hf)), 4),
        "max_sd_p50": round(float(np.median(msd)), 4),
        "max_sd_p95": round(float(np.percentile(msd, 95)), 4),
        "max_sd_max": round(float(np.max(msd)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--upstream-p0", type=str, default="results/upstream/global_baselines.json")
    ap.add_argument("--upstream-p1", type=str, default="results/upstream/three_seed_fortify.json")
    ap.add_argument("--extra-seeds", type=str, default="results/extra_seeds_eval.json")
    ap.add_argument("--out-eb11", type=str, default="results/eb11_converged.json")
    ap.add_argument("--out-csep", type=str, default="results/csep_paired_1000.json")
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(4, min(64, os.cpu_count() or 16)))
    ap.add_argument("--smoke", action="store_true", help="Fast 1-region, 2-seq, 20-sim local smoke check")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    data_dir = Path(args.data_dir)
    p0 = json.loads(Path(args.upstream_p0).read_text())
    p1 = json.loads(Path(args.upstream_p1).read_text())
    qz_ex = json.loads(Path(args.extra_seeds).read_text())

    seqs = load_all_sequences(data_dir)
    id_order = {s["seq_id"]: i for i, s in enumerate(seqs)}
    regions = sorted(list({s["region"] for s in seqs}))

    max_iter = 200
    tol_grad = 1e-6
    d_clip = 6.0
    n_sims = 20 if args.smoke else args.n_sims
    grid_sizes = (12, 30)

    if args.smoke:
        regions = ["SoCal"]
        seqs_eval = [s for s in seqs if s["region"] == "SoCal"][:2]
        scales_grid = [0.25, 1.0]
        op_cutoffs = [("1h", 1.0 / 24.0), ("6h", 6.0 / 24.0)]
        workers = 2
    else:
        seqs_eval = seqs
        scales_grid = SCALES_14
        op_cutoffs = OP_CURVE_T_CTX
        workers = args.workers

    eval_ids_by_reg = {r: [s["seq_id"] for s in seqs_eval if s["region"] == r] for r in regions}

    # --- PART 1: Converged EB11_emp with full R_train region-balanced tuning ---
    scale_tasks = []
    for r in regions:
        th_l = p0["loro_b0_stai_theta"][r]
        sg_l = p0["loro_b0_sigma_global"][r]
        train_ids = [s["seq_id"] for s in seqs if s["region"] != r]
        if args.smoke:
            train_ids = train_ids[:6]
        for h_name, (t_ctx, t_end) in HORIZONS.items():
            for sc in scales_grid:
                scale_tasks.append(("horizon", h_name, r, t_ctx, t_end, sc, th_l, sg_l, train_ids, max_iter, tol_grad, d_clip))
        for lbl, t_ctx in op_cutoffs:
            for sc in scales_grid:
                scale_tasks.append(("op", lbl, r, t_ctx, t_ctx + 3.0, sc, th_l, sg_l, train_ids, max_iter, tol_grad, d_clip))

    print(f"[1/4] Tuning converged EB11_emp ({len(scale_tasks)} full-R_train cells) on {workers} workers...", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(data_dir),)) as ex:
        scale_outs = list(ex.map(_eval_scale_task, scale_tasks))

    best_map: dict[tuple[str, str, str], tuple[float, float]] = {}
    for kind, key_name, r_test, sc, score in scale_outs:
        k = (kind, key_name, r_test)
        if k not in best_map or score > best_map[k][1]:
            best_map[k] = (sc, score)

    eb11_scales = {r: {} for r in regions}
    eb11_op_scales = {r: {} for r in regions}
    for (kind, key_name, r_test), (sc, _) in best_map.items():
        if kind == "horizon":
            eb11_scales[r_test][key_name] = sc
        else:
            eb11_op_scales[r_test][key_name] = sc
    print(f"    Scale tuning done in {time.time() - t1:.1f}s. H1/H2 scales: {eb11_scales}", flush=True)

    # Fit held-out test sequences
    fit_tasks = []
    for r in regions:
        th_l = p0["loro_b0_stai_theta"][r]
        sg_l = p0["loro_b0_sigma_global"][r]
        for sid in eval_ids_by_reg[r]:
            for h_name, (t_ctx, t_end) in HORIZONS.items():
                fit_tasks.append(("horizon", h_name, sid, t_ctx, t_end, eb11_scales[r][h_name], th_l, sg_l, max_iter, tol_grad, d_clip))
            for lbl, t_ctx in op_cutoffs:
                fit_tasks.append(("op", lbl, sid, t_ctx, t_ctx + 3.0, eb11_op_scales[r][lbl], th_l, sg_l, max_iter, tol_grad, d_clip))

    print(f"[2/4] Fitting held-out converged EB11_emp ({len(fit_tasks)} sequence fits)...", flush=True)
    t2 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(data_dir),)) as ex:
        fit_outs = list(ex.map(_fit_test_seq_task, fit_tasks))

    eb11_records = {h: [] for h in HORIZONS}
    eb11_op_records = {lbl: [] for lbl, _ in op_cutoffs}
    eb11_params = {h: {} for h in HORIZONS}
    for out in fit_outs:
        if out["kind"] == "horizon":
            eb11_records[out["key_name"]].append(out["rec"])
            eb11_params[out["key_name"]][out["seq_id"]] = out["param_pack"]
        else:
            eb11_op_records[out["key_name"]].append(out["rec"])

    for h in HORIZONS:
        eb11_records[h].sort(key=lambda r: id_order[r["seq_id"]])
    for lbl, _ in op_cutoffs:
        eb11_op_records[lbl].sort(key=lambda r: id_order[r["seq_id"]])

    conv_stats = {h: _summarize_convergence(eb11_records[h]) for h in HORIZONS}
    conv_stats["op_curve"] = {lbl: _summarize_convergence(eb11_op_records[lbl]) for lbl, _ in op_cutoffs}
    print(f"    Test fits done in {time.time() - t2:.1f}s. H1 conv: {conv_stats['H1_6h_72h']}", flush=True)

    # Volcanic 22 swarms with converged EB11_emp (uniform w_post)
    volc_seqs = load_volcanic_sequences(data_dir / "volcanic")
    if args.smoke:
        volc_seqs = volc_seqs[:2]
    th_all = torch.tensor(
        np.mean([p0["loro_b0_stai_theta"][r] for r in sorted(p0["loro_b0_stai_theta"].keys())], axis=0),
        dtype=torch.float64,
    )
    sg_all = torch.tensor(
        np.mean([p0["loro_b0_sigma_global"][r] for r in sorted(p0["loro_b0_sigma_global"].keys())], axis=0),
        dtype=torch.float64,
    )
    volc_eb11 = {}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        med_sc = float(np.median([eb11_scales[r][h_name] for r in regions]))
        prec_v = (1.0 / torch.clamp(sg_all, min=0.05) ** 2) * med_sc
        beta_v = float(sg_all[11].item())
        recs_v = []
        for sv in volc_seqs:
            th_m, cov_v, dv = fit_sequence_eb_map(
                sv, th_all, prec_v, IDX_EB11, t_ctx,
                use_stai=True, compute_hessian=True,
                max_iter=max_iter, tolerance_grad=tol_grad, delta_clip=d_clip,
                return_diagnostics=True,
            )
            rv = eval_eb11_predictive_ll(
                sv, th_m, cov_v, IDX_EB11, beta_v, t_ctx, t_end,
                use_stai=True, n_draws=16, seed=123,
            )
            recs_v.append({
                "seq_id": sv["seq_id"],
                "region": sv["region"],
                "n_tgt": int(rv["n_tgt"]),
                "ll_total": float(rv["ll_total"]),
                "ll_time": float(rv["ll_time_wpost"]),
                "ll_space": float(rv["ll_space_wpost"]),
                "ll_mag": float(rv["ll_mag_wpost"]),
                "lambda_obs": float(rv["lambda_obs"]),
                "diag": dv,
            })
        volc_eb11[h_name] = recs_v

    # --- PART 2: Exact 5-seed QuakeZero STAI counterfactual ablation ---
    print("[3/4] Running exact 5-seed QuakeZero STAI counterfactual ablation...", flush=True)
    seed_recs = {}
    for s_str in ["101", "202", "303"]:
        seed_recs[s_str] = {h: {r["seq_id"]: r for r in p1["records_per_seed"][s_str][h]["C1b_QuakeZero"]} for h in HORIZONS}
    for s_str in ["404", "505"]:
        seed_recs[s_str] = {h: {r["seq_id"]: r for r in qz_ex["records_per_seed"][s_str][h]["C1b_QuakeZero"]} for h in HORIZONS}

    stai_ablation_5seed = {}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        tot_on, tot_off, tot_n = 0.0, 0.0, 0
        for s in seqs_eval:
            sid = s["seq_id"]
            ll_on_s, ll_off_s, nt_s = [], [], 0
            for s_str in ["101", "202", "303", "404", "505"]:
                rec = seed_recs[s_str][h_name][sid]
                mu_t = torch.tensor(rec["theta"], dtype=torch.float64)
                sg_t = torch.tensor(rec["sigma"], dtype=torch.float64)
                r_on = eval_amortized_npe_predictive(s, mu_t, sg_t, None, t_ctx, t_end, n_draws=16, seed=123, use_stai=True)
                r_off = eval_amortized_npe_predictive(s, mu_t, sg_t, None, t_ctx, t_end, n_draws=16, seed=123, use_stai=False)
                ll_on_s.append(float(r_on["ll_total"]))
                ll_off_s.append(float(r_off["ll_total"]))
                nt_s = int(r_on["n_tgt"])
            tot_on += float(np.mean(ll_on_s))
            tot_off += float(np.mean(ll_off_s))
            tot_n += nt_s
        stai_ablation_5seed[h_name] = {
            "estimator": "5-seed QuakeZero mean predictive LL (matching Table 1)",
            "n_tgt": int(tot_n),
            "ll_stai_on": tot_on / max(tot_n, 1),
            "ll_stai_off": tot_off / max(tot_n, 1),
            "delta_stai_on_minus_off": (tot_on - tot_off) / max(tot_n, 1),
        }

    # --- PART 3: Paired 12x12 & 30x30 1,000-sim Zero-Drop CSEP (6 arms x 2 horizons) ---
    csep_tasks = []
    # Load exact B1d_Laplace_STAI theta + cov_sub directly from global_baselines.json
    b1d_idx = IDX_FULLEB
    b1d_params = {
        h_name: {
            x["seq_id"]: (x["theta"], x["cov_sub"])
            for x in p0["records"][h_name]["B1d_Laplace_STAI"]
        }
        for h_name in HORIZONS
    }

    for h_name, (t_ctx, t_end) in HORIZONS.items():
        for s in seqs_eval:
            sid = s["seq_id"]
            r = s["region"]
            base_seed = 42 + id_order[sid]
            # 1. QuakeZero 5-Seed Mixture
            th_list_5 = [seed_recs[ss][h_name][sid]["theta"] for ss in ["101", "202", "303", "404", "505"]]
            sg_list_5 = [seed_recs[ss][h_name][sid]["sigma"] for ss in ["101", "202", "303", "404", "505"]]
            csep_tasks.append((h_name, "C1b_QuakeZero_5SeedMixture", sid, t_ctx, t_end, {
                "theta_np": np.mean(th_list_5, axis=0),
                "seed_thetas_list": th_list_5,
                "seed_sigmas_list": sg_list_5,
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))
            # 2. Converged EB11_emp (unconstrained)
            ep = eb11_params[h_name][sid]
            csep_tasks.append((h_name, "EB11_emp_Conv", sid, t_ctx, t_end, {
                "theta_np": ep["theta_map"],
                "theta_cov_np": ep["cov_sub"],
                "cov_update_idx": IDX_EB11,
                "extra_diag_idx": [11],
                "extra_diag_sigma": [ep["beta_sig"]],
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))
            # 3. Converged EB11_emp Matched-Width (SD <= 0.66)
            csep_tasks.append((h_name, "EB11_emp_Conv_SD066", sid, t_ctx, t_end, {
                "theta_np": ep["theta_map"],
                "theta_cov_np": ep["cov_sub"],
                "cov_update_idx": IDX_EB11,
                "extra_diag_idx": [11],
                "extra_diag_sigma": [ep["beta_sig"]],
                "max_sd_cap": 0.66,
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))
            # 4. Converged EB11_emp Subcritical (0% supercritical projection)
            csep_tasks.append((h_name, "EB11_emp_Conv_Subcrit", sid, t_ctx, t_end, {
                "theta_np": ep["theta_map"],
                "theta_cov_np": ep["cov_sub"],
                "cov_update_idx": IDX_EB11,
                "extra_diag_idx": [11],
                "extra_diag_sigma": [ep["beta_sig"]],
                "subcritical_filter": True,
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))
            # 5. B1d_Laplace_STAI
            b_th, b_cov = b1d_params[h_name][sid]
            csep_tasks.append((h_name, "B1d_Laplace_STAI", sid, t_ctx, t_end, {
                "theta_np": b_th,
                "theta_cov_np": b_cov,
                "cov_update_idx": b1d_idx,
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))
            # 6. B0_Marginalized
            csep_tasks.append((h_name, "B0_Marginalized", sid, t_ctx, t_end, {
                "theta_np": p0["loro_b0_stai_theta"][r],
                "theta_sigma_np": p0["loro_b0_sigma_global"][r],
                "n_sims": n_sims, "use_stai": True,
                "grid_sizes": grid_sizes, "compute_space_mag_L": True, "seed": base_seed,
            }))

    print(f"[4/4] Running {len(csep_tasks)} paired 12x12 & 30x30 CSEP tasks ({n_sims} sims) on {workers} workers...", flush=True)
    t4 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(data_dir),)) as ex:
        csep_outs = list(ex.map(_csep_worker, csep_tasks))
    print(f"    CSEP finished in {time.time() - t4:.1f}s.", flush=True)

    csep_by_h: dict[str, dict[str, list[dict]]] = {h: {} for h in HORIZONS}
    for o in csep_outs:
        csep_by_h[o["horizon"]].setdefault(o["arm"], []).append(o)
    for h in HORIZONS:
        for arm in csep_by_h[h]:
            csep_by_h[h][arm].sort(key=lambda r: id_order[r["seq_id"]])

    eb11_payload = {
        "meta": {
            "label": "POST-HOC",
            "max_iter": max_iter,
            "tolerance_grad": tol_grad,
            "delta_clip": d_clip,
            "scale_tuning": "full_R_train_region_balanced",
            "grid": scales_grid,
            "smoke": bool(args.smoke),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "scales": eb11_scales,
        "op_scales": eb11_op_scales,
        "convergence_stats": conv_stats,
        "records": eb11_records,
        "op_records": eb11_op_records,
        "volcanic_records": volc_eb11,
        "stai_ablation_5seed": stai_ablation_5seed,
    }
    csep_payload = {
        "meta": {
            "label": "POST-HOC",
            "n_sims": n_sims,
            "grid_sizes": list(grid_sizes),
            "space_mag_L_edges": [0.0, 0.5, 1.0, 1.5, 2.5, 5.25],
            "smoke": bool(args.smoke),
            "elapsed_sec": round(time.time() - t4, 2),
        },
        "csep_results": csep_by_h,
    }
    Path(args.out_eb11).write_text(json.dumps(eb11_payload, indent=2))
    Path(args.out_csep).write_text(json.dumps(csep_payload, indent=2))
    print(f"Saved {args.out_eb11} and {args.out_csep} (total {time.time() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
