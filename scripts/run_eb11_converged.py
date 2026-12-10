#!/usr/bin/env python3
"""Multi-core runner for 11-parameter empirical-prior Laplace EB (EB11_emp) updates.

Updates inside results/csep_v2_corrected.json:
  1. Uncapped EB11_emp prior precision grid [0.0078125 .. 64.0], parallelized across
     all 64 (region, cutoff) tasks simultaneously across CPU cores.
  2. Strict 0.0%-supercritical projected EB11_emp_Subcrit + updated EB11_emp 1,000-sim
     fixed-simulator CSEP (996 tasks across CPU cores).
  3. Uniform posterior-weighted (w_post) component estimator for volcanic EB11_emp
     matching the estimator used across all other marginalized rows of Table 7.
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
    estimate_eb11_empirical_prior_prec,
    eval_eb11_predictive_ll,
    fit_sequence_eb_map,
)
from quakezero.dataset import load_all_sequences, load_volcanic_sequences
from quakezero.etas_core import simulate_sequence_csep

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


def _run_eb11_cell(args: tuple) -> dict:
    kind, key_name, r_test, t_ctx, t_end, data_dir, th_list, sg_list = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    dtype = torch.float64

    seqs = load_all_sequences(Path(data_dir))
    tr_seqs = [s for s in seqs if s["region"] != r_test]
    te_seqs = [s for s in seqs if s["region"] == r_test]

    th_g = torch.tensor(th_list, device=device, dtype=dtype)
    sg_g = torch.tensor(sg_list, device=device, dtype=dtype)
    beta_sig = float(sg_g[11].item())

    prec, best_sc = estimate_eb11_empirical_prior_prec(
        tr_seqs, th_g, sg_g, t_ctx, t_end, use_stai=True
    )
    recs = []
    params = {}
    for s in te_seqs:
        th_map, cov_sub = fit_sequence_eb_map(
            s, th_g, prec, IDX_EB11, t_ctx, use_stai=True, compute_hessian=True, max_iter=24
        )
        r = eval_eb11_predictive_ll(
            s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end, use_stai=True, n_draws=16, seed=123
        )
        recs.append({
            "seq_id": s["seq_id"],
            "region": s["region"],
            "n_tgt": int(r["n_tgt"]),
            "ll_total": float(r["ll_total"]),
            "ll_time": float(r["ll_time"]),
            "ll_space": float(r["ll_space"]),
            "ll_mag": float(r["ll_mag"]),
            "lambda_obs": float(r["lambda_obs"]),
        })
        if kind == "horizon":
            params[s["seq_id"]] = {
                "theta_map": [float(x) for x in th_map.tolist()],
                "cov_sub": [[float(v) for v in row] for row in cov_sub.tolist()],
                "beta_sigma": beta_sig,
            }
    return {
        "kind": kind,
        "key_name": key_name,
        "region": r_test,
        "scale": float(best_sc),
        "records": recs,
        "params": params,
    }


def _csep_worker(task: dict) -> dict:
    res = simulate_sequence_csep(
        seq_np=task["seq_np"],
        theta_np=task["theta_np"],
        t_start=task["t_start"],
        t_end=task["t_end"],
        n_sims=task["n_sims"],
        use_stai=True,
        theta_cov_np=task["theta_cov_np"],
        cov_update_idx=IDX_EB11,
        extra_diag_idx=[11],
        extra_diag_sigma=task["extra_diag_sigma"],
        subcritical_filter=task["subcritical_filter"],
        seed=task["seed"],
    )
    return {
        "horizon": task["horizon"],
        "arm": task["arm"],
        "seq_id": task["seq_id"],
        "region": task["region"],
        **res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--upstream-p0", type=str, default="results/upstream/global_baselines.json")
    ap.add_argument("--csep-v2-json", type=str, default="results/csep_v2_corrected.json")
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(8, min(64, os.cpu_count() or 16)))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    data_dir = Path(args.data_dir)
    p0 = json.loads(Path(args.upstream_p0).read_text())
    csep_v2 = json.loads(Path(args.csep_v2_json).read_text())

    seqs = load_all_sequences(data_dir)
    id_order = {s["seq_id"]: i for i, s in enumerate(seqs)}
    seq_np_by_id = {s["seq_id"]: _seq_to_np(s) for s in seqs}
    regions = sorted(list({s["region"] for s in seqs}))

    # 1. Parallelize ALL 64 (region, cutoff) EB11_emp cells across all workers
    cell_tasks = []
    for r in regions:
        th_l = p0["loro_b0_stai_theta"][r]
        sg_l = p0["loro_b0_sigma_global"][r]
        for h_name, (t_ctx, t_end) in HORIZONS.items():
            cell_tasks.append(("horizon", h_name, r, t_ctx, t_end, str(data_dir), th_l, sg_l))
        for lbl, t_ctx in OP_CURVE_T_CTX:
            cell_tasks.append(("op", lbl, r, t_ctx, t_ctx + 3.0, str(data_dir), th_l, sg_l))

    print(f"[1/3] Running {len(cell_tasks)} uncapped EB11_emp (region, cutoff) tasks on {args.workers} workers...", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        cell_outs = list(ex.map(_run_eb11_cell, cell_tasks))

    eb11_scales = {r: {} for r in regions}
    eb11_op_scales = {r: {} for r in regions}
    eb11_records = {h: [] for h in HORIZONS}
    eb11_op_records = {lbl: [] for lbl, _ in OP_CURVE_T_CTX}
    eb11_params = {h: {} for h in HORIZONS}

    for co in cell_outs:
        if co["kind"] == "horizon":
            eb11_scales[co["region"]][co["key_name"]] = co["scale"]
            eb11_records[co["key_name"]].extend(co["records"])
            eb11_params[co["key_name"]].update(co["params"])
        else:
            eb11_op_scales[co["region"]][co["key_name"]] = co["scale"]
            eb11_op_records[co["key_name"]].extend(co["records"])

    for h in HORIZONS:
        eb11_records[h].sort(key=lambda x: id_order[x["seq_id"]])
    for lbl, _ in OP_CURVE_T_CTX:
        eb11_op_records[lbl].sort(key=lambda x: id_order[x["seq_id"]])

    print(f"  EB11_emp uncapped done in {time.time() - t1:.1f}s!", flush=True)
    print(f"  H1 scales: { {r: eb11_scales[r]['H1_6h_72h'] for r in regions} }", flush=True)
    print(f"  H2 scales: { {r: eb11_scales[r]['H2_24h_7d'] for r in regions} }", flush=True)

    # 2. Volcanic EB11_emp with uniform w_post component estimator matching Table 7
    print("[2/3] Running volcanic EB11_emp with uniform w_post component estimator...", flush=True)
    volc_seqs = load_volcanic_sequences(data_dir / "volcanic")
    th_volc_g = torch.tensor(
        np.mean([p0["loro_b0_stai_theta"][r] for r in regions], axis=0), dtype=torch.float64
    )
    sg_volc_g = torch.tensor(
        np.mean([p0["loro_b0_sigma_global"][r] for r in regions], axis=0), dtype=torch.float64
    )
    volc_eb11 = {}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        med_sc = float(np.median([eb11_scales[r][h_name] for r in regions]))
        prec_v = (1.0 / torch.clamp(sg_volc_g, min=0.05) ** 2) * med_sc
        beta_sig_v = float(sg_volc_g[11].item())
        recs_v = []
        for s in volc_seqs:
            th_m, cov_s = fit_sequence_eb_map(s, th_volc_g, prec_v, IDX_EB11, t_ctx, use_stai=True, compute_hessian=True, max_iter=24)
            r = eval_eb11_predictive_ll(s, th_m, cov_s, IDX_EB11, beta_sig_v, t_ctx, t_end, use_stai=True, n_draws=16, seed=123)
            recs_v.append({
                "seq_id": s["seq_id"],
                "n_tgt": int(r["n_tgt"]),
                "ll_total": float(r["ll_total"]),
                "ll_time": float(r["ll_time_wpost"]),
                "ll_space": float(r["ll_space_wpost"]),
                "ll_mag": float(r["ll_mag_wpost"]),
                "lambda_obs": float(r["lambda_obs"]),
            })
        volc_eb11[h_name] = recs_v

    # 3. Run fixed-simulator 1,000-sim CSEP for EB11_emp and true 0.0%-supercritical EB11_emp_Subcrit
    print(f"[3/3] Running {args.n_sims}-sim CSEP for EB11_emp + true-0%-supercrit EB11_emp_Subcrit on {args.workers} workers...", flush=True)
    t3 = time.time()
    csep_tasks = []
    for h_idx, (h_name, (t_ctx, t_end)) in enumerate(HORIZONS.items()):
        for s_idx, s in enumerate(seqs):
            sid = s["seq_id"]
            reg = s["region"]
            snp = seq_np_by_id[sid]
            ep11 = eb11_params[h_name][sid]
            base_seed = 80000 + h_idx * 10000 + s_idx
            for arm_k, subcrit, s_off in [("EB11_emp", False, 6), ("EB11_emp_Subcrit", True, 7)]:
                csep_tasks.append({
                    "horizon": h_name,
                    "arm": arm_k,
                    "seq_id": sid,
                    "region": reg,
                    "seq_np": snp,
                    "theta_np": np.array(ep11["theta_map"], dtype=np.float64),
                    "theta_cov_np": np.array(ep11["cov_sub"], dtype=np.float64),
                    "extra_diag_sigma": np.array([ep11["beta_sigma"]], dtype=np.float64),
                    "subcritical_filter": subcrit,
                    "t_start": t_ctx,
                    "t_end": t_end,
                    "n_sims": args.n_sims,
                    "seed": base_seed + s_off,
                })

    new_csep = {h: {"EB11_emp": [], "EB11_emp_Subcrit": []} for h in HORIZONS}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_csep_worker, csep_tasks, chunksize=4):
            new_csep[res["horizon"]][res["arm"]].append(res)

    for h in HORIZONS:
        for arm_k in ("EB11_emp", "EB11_emp_Subcrit"):
            new_csep[h][arm_k].sort(key=lambda x: id_order[x["seq_id"]])
            csep_v2["fixed_csep_1000"][h][arm_k] = new_csep[h][arm_k]
            sup_mean = float(np.mean([x["frac_supercritical"] for x in new_csep[h][arm_k]]))
            p4 = float(np.mean([x["pass_rate_4"] for x in new_csep[h][arm_k]])) * 100.0
            print(f"  [{h}] {arm_k:<18}: 4-test={p4:.2f}% | frac_supercrit={sup_mean*100:.2f}%", flush=True)

    csep_v2["eb11_emp"] = {
        "scales": eb11_scales,
        "op_scales": eb11_op_scales,
        "records": eb11_records,
        "op_records": eb11_op_records,
        "volcanic_records": volc_eb11,
    }
    for h in HORIZONS:
        csep_v2["marginal_components"][h]["EB11_emp"] = eb11_records[h]
    csep_v2["meta"]["eb11_update_elapsed_sec"] = round(time.time() - t0, 1)
    csep_v2["meta"]["simulator_fixes"] = list(set(csep_v2["meta"]["simulator_fixes"] + [
        "eb11_emp_interior_grid_0.0078125_to_64",
        "eb11_subcrit_strict_projection_0pct_supercritical",
        "volcanic_uniform_wpost_component_estimator",
    ]))

    Path(args.csep_v2_json).write_text(json.dumps(csep_v2, indent=2))
    print(f"Updated {args.csep_v2_json} cleanly in {time.time() - t0:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
