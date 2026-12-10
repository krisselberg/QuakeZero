"""Corrected fixed-simulator 1,000-sim CSEP, 11-parameter empirical-prior Laplace EB,
true 5-seed mixture CSEP, marginal component LLs, STAI ablation, and end-to-end CPU latency.

Runs cleanly across multi-core CPU workers on the exact 8-region LORO dataset with
strict R_train-only tuning and zero test-set leakage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from quakezero.baselines import (
    IDX_EB11,
    IDX_FULLEB,
    IDX_NOBETA,
    estimate_eb11_empirical_prior_prec,
    eval_diag_predictive_ll,
    eval_eb11_predictive_ll,
    eval_laplace_predictive_ll,
    fit_sequence_eb_map,
)
from quakezero.dataset import load_all_sequences, load_volcanic_sequences
from quakezero.etas_core import (
    default_init_theta,
    eval_sequence_ll,
    simulate_sequence_csep,
    unpack_theta_np,
)
from quakezero.model import (
    QuakeZeroMeanEncoder,
    QuakeZeroSigmaHead,
    benchmark_end_to_end_latency,
    eval_amortized_npe_predictive,
)
from quakezero.neural_tpp import (
    NeuralSTPP_RECAST,
    benchmark_neural_tpp_latency,
)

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
ALL_5_SEEDS = ["101", "202", "303", "404", "505"]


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


def _run_eb11_fold(args: tuple) -> dict:
    (
        r_test,
        data_dir,
        theta_glob_list,
        sigma_glob_list,
        smoke,
    ) = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    dtype = torch.float64

    seqs = load_all_sequences(Path(data_dir))
    tr_seqs = [s for s in seqs if s["region"] != r_test]
    te_seqs = [s for s in seqs if s["region"] == r_test]
    if smoke:
        tr_seqs = tr_seqs[:6]
        te_seqs = te_seqs[:2]

    th_g = torch.tensor(theta_glob_list, device=device, dtype=dtype)
    sg_g = torch.tensor(sigma_glob_list, device=device, dtype=dtype)
    beta_sig = float(sg_g[11].item())

    out_records = {h: [] for h in HORIZONS}
    out_scales = {}
    out_params = {h: {} for h in HORIZONS}

    for h_name, (t_ctx, t_end) in HORIZONS.items():
        prec, best_sc = estimate_eb11_empirical_prior_prec(
            tr_seqs, th_g, sg_g, t_ctx, t_end, use_stai=True
        )
        out_scales[h_name] = float(best_sc)
        for s in te_seqs:
            th_map, cov_sub = fit_sequence_eb_map(
                s, th_g, prec, IDX_EB11, t_ctx, use_stai=True, compute_hessian=True, max_iter=24
            )
            r = eval_eb11_predictive_ll(
                s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end, use_stai=True, n_draws=16, seed=123
            )
            out_records[h_name].append({
                "seq_id": s["seq_id"],
                "region": s["region"],
                "n_tgt": int(r["n_tgt"]),
                "ll_total": float(r["ll_total"]),
                "ll_time": float(r["ll_time"]),
                "ll_space": float(r["ll_space"]),
                "ll_mag": float(r["ll_mag"]),
                "lambda_obs": float(r["lambda_obs"]),
            })
            out_params[h_name][s["seq_id"]] = {
                "theta_map": [float(x) for x in th_map.tolist()],
                "cov_sub": [[float(v) for v in row] for row in cov_sub.tolist()],
                "beta_sigma": beta_sig,
            }

    # Operational Early-Hour Curve (1h..72h -> next 72h)
    op_records = {lbl: [] for lbl, _ in OP_CURVE_T_CTX}
    op_scales = {}
    for lbl, t_ctx in OP_CURVE_T_CTX:
        t_end = t_ctx + 3.0
        prec, best_sc = estimate_eb11_empirical_prior_prec(
            tr_seqs, th_g, sg_g, t_ctx, t_end, use_stai=True
        )
        op_scales[lbl] = float(best_sc)
        for s in te_seqs:
            th_map, cov_sub = fit_sequence_eb_map(
                s, th_g, prec, IDX_EB11, t_ctx, use_stai=True, compute_hessian=True, max_iter=24
            )
            r = eval_eb11_predictive_ll(
                s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end, use_stai=True, n_draws=16, seed=123
            )
            op_records[lbl].append({
                "seq_id": s["seq_id"],
                "region": s["region"],
                "n_tgt": int(r["n_tgt"]),
                "ll_total": float(r["ll_total"]),
                "ll_time": float(r["ll_time"]),
                "ll_space": float(r["ll_space"]),
                "ll_mag": float(r["ll_mag"]),
                "lambda_obs": float(r["lambda_obs"]),
            })

    return {
        "region": r_test,
        "scales": out_scales,
        "op_scales": op_scales,
        "records": out_records,
        "op_records": op_records,
        "params": out_params,
    }


def _csep_worker(task: dict) -> dict:
    res = simulate_sequence_csep(
        seq_np=task["seq_np"],
        theta_np=task["theta_np"],
        t_start=task["t_start"],
        t_end=task["t_end"],
        n_sims=task["n_sims"],
        use_stai=True,
        f2b_np=task.get("f2b_np"),
        theta_sigma_np=task.get("theta_sigma_np"),
        theta_cov_np=task.get("theta_cov_np"),
        cov_update_idx=task.get("cov_update_idx"),
        extra_diag_idx=task.get("extra_diag_idx"),
        extra_diag_sigma=task.get("extra_diag_sigma"),
        seed_thetas_list=task.get("seed_thetas_list"),
        seed_sigmas_list=task.get("seed_sigmas_list"),
        subcritical_filter=task.get("subcritical_filter", False),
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
    ap.add_argument("--upstream-p1", type=str, default="results/upstream/three_seed_fortify.json")
    ap.add_argument("--upstream-volc", type=str, default="results/upstream/volcanic_reference.json")
    ap.add_argument("--extra-seeds", type=str, default="results/extra_seeds_eval.json")
    ap.add_argument("--out", type=str, default="results/csep_v2_corrected.json")
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(4, min(32, os.cpu_count() or 8)))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0_all = time.time()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    dtype = torch.float64

    data_dir = Path(args.data_dir)
    p0 = json.loads(Path(args.upstream_p0).read_text())
    p1 = json.loads(Path(args.upstream_p1).read_text())
    volc_up = json.loads(Path(args.upstream_volc).read_text())
    extra = json.loads(Path(args.extra_seeds).read_text())

    seqs = load_all_sequences(data_dir)
    if args.smoke:
        args.n_sims = 8
        args.workers = 2
    seq_by_id = {s["seq_id"]: s for s in seqs}
    seq_np_by_id = {s["seq_id"]: _seq_to_np(s) for s in seqs}
    regions = sorted(list({s["region"] for s in seqs}))

    # Gather all 5 seeds' QuakeZero theta & sigma per sequence
    qz_by_seed = {}
    for s_id in ["101", "202", "303"]:
        qz_by_seed[s_id] = {
            h: {r["seq_id"]: r for r in p1["records_per_seed"][s_id][h]["C1b_QuakeZero"]}
            for h in HORIZONS
        }
    for s_id in ["404", "505"]:
        qz_by_seed[s_id] = {
            h: {r["seq_id"]: r for r in extra["records_per_seed"][s_id][h]["C1b_QuakeZero"]}
            for h in HORIZONS
        }

    # 1. Run unhandicapped 11-parameter empirical-prior Laplace EB (EB11_emp) across all 8 LORO regions
    print(f"[1/6] Running EB11_emp across 8 LORO regions on {min(8, args.workers)} workers...", flush=True)
    t1 = time.time()
    fold_tasks = [
        (
            r,
            str(data_dir),
            p0["loro_b0_stai_theta"][r],
            p0["loro_b0_sigma_global"][r],
            bool(args.smoke),
        )
        for r in (["SoCal"] if args.smoke else regions)
    ]
    with ProcessPoolExecutor(max_workers=min(8, args.workers)) as ex:
        eb11_folds = list(ex.map(_run_eb11_fold, fold_tasks))

    eb11_records = {h: [] for h in HORIZONS}
    eb11_op_records = {lbl: [] for lbl, _ in OP_CURVE_T_CTX}
    eb11_params = {h: {} for h in HORIZONS}
    eb11_scales = {}
    eb11_op_scales = {}
    for f in eb11_folds:
        r = f["region"]
        eb11_scales[r] = f["scales"]
        eb11_op_scales[r] = f["op_scales"]
        for h in HORIZONS:
            eb11_records[h].extend(f["records"][h])
            eb11_params[h].update(f["params"][h])
        for lbl, _ in OP_CURVE_T_CTX:
            eb11_op_records[lbl].extend(f["op_records"][lbl])

    # Sort consistently by manifest order
    id_order = {s["seq_id"]: i for i, s in enumerate(seqs)}
    for h in HORIZONS:
        eb11_records[h].sort(key=lambda x: id_order[x["seq_id"]])
    for lbl, _ in OP_CURVE_T_CTX:
        eb11_op_records[lbl].sort(key=lambda x: id_order[x["seq_id"]])
    print(f"  EB11_emp done in {time.time() - t1:.1f}s; H1 scales={ {r: eb11_scales[r]['H1_6h_72h'] for r in eb11_scales} }", flush=True)

    # Volcanic swarms EB11_emp (using full-corpus pooled prior + mean sigma_global from LORO)
    volc_seqs = load_volcanic_sequences(data_dir / "volcanic")
    if args.smoke:
        volc_seqs = volc_seqs[:2]
    th_volc_g = torch.tensor(
        np.mean([p0["loro_b0_stai_theta"][r] for r in regions], axis=0), device=device, dtype=dtype
    )
    sg_volc_g = torch.tensor(
        np.mean([p0["loro_b0_sigma_global"][r] for r in regions], axis=0), device=device, dtype=dtype
    )
    volc_eb11 = {}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        med_sc = float(np.median([eb11_scales[r][h_name] for r in eb11_scales]))
        prec_v = (1.0 / torch.clamp(sg_volc_g, min=0.05) ** 2) * med_sc
        beta_sig_v = float(sg_volc_g[11].item())
        recs_v = []
        for s in volc_seqs:
            th_m, cov_s = fit_sequence_eb_map(s, th_volc_g, prec_v, IDX_EB11, t_ctx, use_stai=True, compute_hessian=True, max_iter=24)
            r = eval_eb11_predictive_ll(s, th_m, cov_s, IDX_EB11, beta_sig_v, t_ctx, t_end, use_stai=True, n_draws=16, seed=123)
            recs_v.append({"seq_id": s["seq_id"], **r})
        volc_eb11[h_name] = recs_v

    # 2. Recompute proper marginal predictive component LLs (logsumexp per component, zero KL bias)
    print("[2/6] Recomputing proper marginal predictive component LLs...", flush=True)
    t2 = time.time()
    eval_seqs = [s for s in seqs if s["seq_id"] in eb11_params["H1_6h_72h"]] if args.smoke else seqs
    marg_components = {h: {} for h in HORIZONS}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        # B0_Marginalized
        b0m_recs = []
        for s in eval_seqs:
            th_g = torch.tensor(p0["loro_b0_stai_theta"][s["region"]], device=device, dtype=dtype)
            sg_g = torch.tensor(p0["loro_b0_sigma_global"][s["region"]], device=device, dtype=dtype)
            r = eval_diag_predictive_ll(s, th_g, sg_g, t_ctx, t_end, n_draws=16, seed=123)
            b0m_recs.append({"seq_id": s["seq_id"], "region": s["region"], **r})
        marg_components[h_name]["B0_Marginalized"] = b0m_recs

        # B1d_Laplace_STAI & B1_NoBetaUpdate
        for arm_k, u_idx in [("B1d_Laplace_STAI", IDX_FULLEB), ("B1_NoBetaUpdate", IDX_NOBETA)]:
            recs_a = []
            arm_by_id = {x["seq_id"]: x for x in p0["records"][h_name][arm_k]}
            for s in eval_seqs:
                x = arm_by_id[s["seq_id"]]
                th_m = torch.tensor(x["theta"], device=device, dtype=dtype)
                cov_s = torch.tensor(x["cov_sub"], device=device, dtype=dtype)
                r = eval_laplace_predictive_ll(s, th_m, cov_s, u_idx, t_ctx, t_end, use_stai=True, n_draws=16, seed=123)
                recs_a.append({"seq_id": s["seq_id"], "region": s["region"], **r})
            marg_components[h_name][arm_k] = recs_a

        # EB11_emp already uses _marginal_lse
        marg_components[h_name]["EB11_emp"] = eb11_records[h_name]

        # QuakeZero 5 seeds
        qz_per_seed_m = {}
        for s_id in ALL_5_SEEDS:
            recs_s = []
            for s in eval_seqs:
                x = qz_by_seed[s_id][h_name][s["seq_id"]]
                th_m = torch.tensor(x["theta"], device=device, dtype=dtype)
                sg_m = torch.tensor(x["sigma"], device=device, dtype=dtype)
                r = eval_amortized_npe_predictive(s, th_m, sg_m, None, t_ctx, t_end, n_draws=16, seed=123)
                recs_s.append({"seq_id": s["seq_id"], "region": s["region"], **r})
            qz_per_seed_m[s_id] = recs_s
        # Average across 5 seeds per sequence
        qz_5_avg = []
        for idx_s, s in enumerate(eval_seqs):
            qz_5_avg.append({
                "seq_id": s["seq_id"],
                "region": s["region"],
                "n_tgt": int(qz_per_seed_m["101"][idx_s]["n_tgt"]),
                "ll_total": float(np.mean([qz_per_seed_m[sd][idx_s]["ll_total"] for sd in ALL_5_SEEDS])),
                "ll_time": float(np.mean([qz_per_seed_m[sd][idx_s]["ll_time"] for sd in ALL_5_SEEDS])),
                "ll_space": float(np.mean([qz_per_seed_m[sd][idx_s]["ll_space"] for sd in ALL_5_SEEDS])),
                "ll_mag": float(np.mean([qz_per_seed_m[sd][idx_s]["ll_mag"] for sd in ALL_5_SEEDS])),
                "lambda_obs": float(np.mean([qz_per_seed_m[sd][idx_s]["lambda_obs"] for sd in ALL_5_SEEDS])),
            })
        marg_components[h_name]["C1b_QuakeZero"] = qz_5_avg
    print(f"  Marginal components done in {time.time() - t2:.1f}s", flush=True)

    # 3. STAI Counterfactual Ablation (use_stai=False vs True on QuakeZero frozen 5-seed predictions)
    print("[3/6] Running STAI counterfactual ablation (1h, H1, H2)...", flush=True)
    t3 = time.time()
    stai_ablation = {}
    # For 1h [1h, 72h), evaluate using H1 theta/sigma; for H1 and H2 use exact horizon theta/sigma
    ab_windows = [
        ("1h_72h", 1.0 / 24.0, 3.0, "H1_6h_72h"),
        ("H1_6h_72h", 0.25, 3.0, "H1_6h_72h"),
        ("H2_24h_7d", 1.0, 7.0, "H2_24h_7d"),
    ]
    for w_lbl, t_st, t_en, src_h in ab_windows:
        tot_on, tot_off, tot_n = 0.0, 0.0, 0
        for s in seqs:
            # 5-seed mean theta for clean counterfactual delta
            th_mean = torch.tensor(
                np.mean([qz_by_seed[sd][src_h][s["seq_id"]]["theta"] for sd in ALL_5_SEEDS], axis=0),
                device=device, dtype=dtype,
            )
            r_on = eval_sequence_ll(s, th_mean, t_st, t_en, use_stai=True)
            r_off = eval_sequence_ll(s, th_mean, t_st, t_en, use_stai=False)
            tot_on += float(r_on["ll_total"].item())
            tot_off += float(r_off["ll_total"].item())
            tot_n += int(r_on["n_tgt"])
        stai_ablation[w_lbl] = {
            "n_tgt": tot_n,
            "ll_stai_on": round(tot_on / max(tot_n, 1), 6),
            "ll_stai_off": round(tot_off / max(tot_n, 1), 6),
            "delta_stai_on_minus_off": round((tot_on - tot_off) / max(tot_n, 1), 6),
        }
    print(f"  STAI ablation done in {time.time() - t3:.1f}s: {stai_ablation}", flush=True)

    # 4. R^2 vs D_R Spatial Kernel Tail Leakage Across All 249 Mainshocks
    print("[4/6] Computing R^2 vs D_R spatial kernel mass outside 150 km...", flush=True)
    tail_fracs = []
    for s in seqs:
        th_m = np.mean([qz_by_seed[sd]["H1_6h_72h"][s["seq_id"]]["theta"] for sd in ALL_5_SEEDS], axis=0)
        pt = unpack_theta_np(th_m, use_stai=True)
        # Mainshock dm at t=0
        idx_ms = int(np.argmin(np.abs(s["t_days_np"])))
        dm_ms = float(s["dm_np"][idx_ms])
        d_ms = pt["d0"] * math.exp(min(12.0, pt["gamma_sp"] * dm_ms))
        R = float(s["radius_km"])
        # Exact Lomax 2D tail integral P(||x|| > R) = (1 + R^2 / d)^(-rho)
        p_out = (1.0 + (R * R) / d_ms) ** (-pt["rho"])
        tail_fracs.append({"seq_id": s["seq_id"], "dm_ms": dm_ms, "p_outside_dr": float(p_out)})
    vals_out = np.array([x["p_outside_dr"] for x in tail_fracs])
    max_item = max(tail_fracs, key=lambda x: x["p_outside_dr"])
    r2_vs_dr = {
        "median_pct": round(float(np.median(vals_out) * 100.0), 2),
        "p90_pct": round(float(np.percentile(vals_out, 90) * 100.0), 2),
        "max_pct": round(float(max_item["p_outside_dr"] * 100.0), 2),
        "max_seq_id": max_item["seq_id"],
    }
    print(f"  R^2 vs D_R tail leakage: {r2_vs_dr}", flush=True)

    # 5. Same-Host True End-to-End 1-Thread CPU Latency Benchmark
    print("[5/6] Running true 1-thread CPU end-to-end latency benchmark...", flush=True)
    t5 = time.time()
    socal_02 = [s for s in seqs if s["region"] == "SoCal"][2]
    nz_kaikoura = max([s for s in seqs if s["region"] == "NZ_GeoNet"], key=lambda x: int(np.sum((x["t_days_np"] >= 0) & (x["t_days_np"] < 1.0))))
    bench_cases = [
        ("SoCal_6h", socal_02, 0.25),
        ("SoCal_24h", socal_02, 1.0),
        ("Kaikoura_24h", nz_kaikoura, 1.0),
    ]
    # Instantiate clean QuakeZero & NeuralTPP modules with identical dimensions
    qz_models = [QuakeZeroMeanEncoder(in_dim=73, hidden=48, use_f2b=False, dropout=0.0, dtype=torch.float32).eval() for _ in range(3)]
    qz_sig = QuakeZeroSigmaHead(in_dim=73, hidden=32, dtype=torch.float32).eval()
    ntpp_m = NeuralSTPP_RECAST(in_dim=10, hidden_dim=64, n_time_mix=16, dropout=0.0).eval()
    th_def = default_init_theta(device=device, dtype=dtype)
    mu_z = np.zeros(73, dtype=np.float32)
    sd_z = np.ones(73, dtype=np.float32)

    latency_e2e = {}
    for cname, bseq, btctx in (bench_cases[:1] if args.smoke else bench_cases):
        qz_lat = benchmark_end_to_end_latency(qz_models, qz_sig, bseq, btctx, th_def, mu_z, sd_z, n_repeats=3 if args.smoke else 30)
        ntpp_lat = benchmark_neural_tpp_latency(ntpp_m, bseq, t_ctx=btctx)
        # EB11_emp end-to-end 1-thread CPU timing (5 repeats for speed)
        th_g = torch.tensor(p0["loro_b0_stai_theta"][bseq["region"]], device=device, dtype=dtype)
        sg_g = torch.tensor(p0["loro_b0_sigma_global"][bseq["region"]], device=device, dtype=dtype)
        sc_reg = eb11_scales.get(bseq["region"], {"H1_6h_72h": 1.0, "H2_24h_7d": 1.0})
        prec_b = (1.0 / torch.clamp(sg_g, min=0.05) ** 2) * sc_reg["H1_6h_72h" if btctx <= 0.25 else "H2_24h_7d"]
        eb_times = []
        for _ in range(2 if args.smoke else 5):
            tb0 = time.perf_counter()
            fit_sequence_eb_map(bseq, th_g, prec_b, IDX_EB11, btctx, use_stai=True, compute_hessian=True, max_iter=24)
            eb_times.append((time.perf_counter() - tb0) * 1000.0)
        latency_e2e[cname] = {
            "seq_id": bseq["seq_id"],
            "t_ctx_days": btctx,
            "quakezero": qz_lat,
            "neural_tpp": {
                "gru_only_ms": ntpp_lat["cpu_1thread_batch1_ms"],
                "end_to_end_ms": ntpp_lat["cpu_1thread_end_to_end_ms"],
            },
            "eb11_emp_end_to_end_ms": {
                "median": round(float(np.median(eb_times)), 2),
                "min": round(float(np.min(eb_times)), 2),
                "max": round(float(np.max(eb_times)), 2),
            },
        }
    print(f"  Latency benchmark done in {time.time() - t5:.1f}s", flush=True)

    # 6. Full Fixed-Simulator 1,000-Sim Zero-Drop CSEP Across ALL 10 ETAS Arms
    print(f"[6/6] Running fixed-simulator {args.n_sims}-sim Zero-Drop CSEP across 10 ETAS arms on {args.workers} workers...", flush=True)
    t6 = time.time()
    csep_tasks = []
    for h_idx, (h_name, (t_ctx, t_end)) in enumerate(HORIZONS.items()):
        p0_h = p0["records"][h_name]
        b0_by_id = {x["seq_id"]: x for x in p0_h["B0_STAI"]}
        b1c_by_id = {x["seq_id"]: x for x in p0_h["B1c_FullEB_STAI"]}
        b1d_by_id = {x["seq_id"]: x for x in p0_h["B1d_Laplace_STAI"]}
        b1n_by_id = {x["seq_id"]: x for x in p0_h["B1_NoBetaUpdate"]}
        c2_by_id = {x["seq_id"]: x for x in p1["records_per_seed"]["101"][h_name]["C2_QuakeZero_FaultEcho"]}

        for s_idx, s in enumerate(eval_seqs):
            sid = s["seq_id"]
            reg = s["region"]
            snp = seq_np_by_id[sid]
            base_seed = 80000 + h_idx * 10000 + s_idx

            th_b0 = np.array(p0["loro_b0_stai_theta"][reg], dtype=np.float64)
            sg_b0 = np.array(p0["loro_b0_sigma_global"][reg], dtype=np.float64)

            # 1. B0_STAI (Point)
            csep_tasks.append({
                "horizon": h_name, "arm": "B0_STAI", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": th_b0, "t_start": t_ctx, "t_end": t_end,
                "n_sims": args.n_sims, "seed": base_seed + 1,
            })
            # 2. B0_Marginalized (Post-Pred)
            csep_tasks.append({
                "horizon": h_name, "arm": "B0_Marginalized", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": th_b0, "theta_sigma_np": sg_b0,
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 2,
            })
            # 3. B1c_FullEB_STAI (MAP Point)
            csep_tasks.append({
                "horizon": h_name, "arm": "B1c_FullEB_STAI", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(b1c_by_id[sid]["theta"], dtype=np.float64),
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 3,
            })
            # 4. B1d_Laplace_STAI (Laplace Post-Pred)
            csep_tasks.append({
                "horizon": h_name, "arm": "B1d_Laplace_STAI", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(b1d_by_id[sid]["theta"], dtype=np.float64),
                "theta_cov_np": np.array(b1d_by_id[sid]["cov_sub"], dtype=np.float64),
                "cov_update_idx": IDX_FULLEB,
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 4,
            })
            # 5. B1_NoBetaUpdate (Fixed-beta Laplace Post-Pred)
            csep_tasks.append({
                "horizon": h_name, "arm": "B1_NoBetaUpdate", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(b1n_by_id[sid]["theta"], dtype=np.float64),
                "theta_cov_np": np.array(b1n_by_id[sid]["cov_sub"], dtype=np.float64),
                "cov_update_idx": IDX_NOBETA,
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 5,
            })
            # 6. EB11_emp (Unhandicapped 11-param Laplace + marginalized beta Post-Pred)
            ep11 = eb11_params[h_name][sid]
            csep_tasks.append({
                "horizon": h_name, "arm": "EB11_emp", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(ep11["theta_map"], dtype=np.float64),
                "theta_cov_np": np.array(ep11["cov_sub"], dtype=np.float64),
                "cov_update_idx": IDX_EB11,
                "extra_diag_idx": [11],
                "extra_diag_sigma": np.array([ep11["beta_sigma"]], dtype=np.float64),
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 6,
            })
            # 7. EB11_emp_Subcrit (Subcritical-filtered BR_365d < 1.0 Post-Pred control)
            csep_tasks.append({
                "horizon": h_name, "arm": "EB11_emp_Subcrit", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(ep11["theta_map"], dtype=np.float64),
                "theta_cov_np": np.array(ep11["cov_sub"], dtype=np.float64),
                "cov_update_idx": IDX_EB11,
                "extra_diag_idx": [11],
                "extra_diag_sigma": np.array([ep11["beta_sigma"]], dtype=np.float64),
                "subcritical_filter": True,
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 7,
            })
            # 8. C2_QuakeZero_FaultEcho (Anisotropic Tip ablation, seed 101)
            c2r = c2_by_id[sid]
            csep_tasks.append({
                "horizon": h_name, "arm": "C2_QuakeZero_FaultEcho", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(c2r["theta"], dtype=np.float64),
                "theta_sigma_np": np.array(c2r["sigma"], dtype=np.float64),
                "f2b_np": c2r.get("f2b"),
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 8,
            })
            # 9. C1b_QuakeZero (Seed 101 Post-Pred)
            q101 = qz_by_seed["101"][h_name][sid]
            csep_tasks.append({
                "horizon": h_name, "arm": "C1b_QuakeZero", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(q101["theta"], dtype=np.float64),
                "theta_sigma_np": np.array(q101["sigma"], dtype=np.float64),
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 9,
            })
            # 10. C1b_QuakeZero_5SeedMixture (TRUE 5-seed epistemic mixture: 200 sims/seed * 5 seeds)
            csep_tasks.append({
                "horizon": h_name, "arm": "C1b_QuakeZero_5SeedMixture", "seq_id": sid, "region": reg,
                "seq_np": snp, "theta_np": np.array(q101["theta"], dtype=np.float64),
                "seed_thetas_list": [np.array(qz_by_seed[sd][h_name][sid]["theta"], dtype=np.float64) for sd in ALL_5_SEEDS],
                "seed_sigmas_list": [np.array(qz_by_seed[sd][h_name][sid]["sigma"], dtype=np.float64) for sd in ALL_5_SEEDS],
                "t_start": t_ctx, "t_end": t_end, "n_sims": args.n_sims, "seed": base_seed + 10,
            })

    csep_out = {h: {} for h in HORIZONS}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_csep_worker, csep_tasks, chunksize=8):
            csep_out[res["horizon"]].setdefault(res["arm"], []).append(res)

    for h in HORIZONS:
        for arm in csep_out[h]:
            csep_out[h][arm].sort(key=lambda x: id_order[x["seq_id"]])
    print(f"  Fixed-simulator CSEP ({len(csep_tasks)} seq-arm runs) done in {time.time() - t6:.1f}s", flush=True)

    payload = {
        "meta": {
            "elapsed_sec": round(time.time() - t0_all, 1),
            "n_sims": args.n_sims,
            "workers": args.workers,
            "simulator_fixes": [
                "piecewise_exponential_STAI_parity_with_eval_sequence_ll",
                "background_KDE_sigma_15km_parity_with_dataset",
                "exact_poisson_L_test_minus_lgamma_k_plus_1",
                "runaway_zero_grid_bug_fixed",
                "true_5seed_epistemic_mixture_200_per_seed",
            ],
        },
        "eb11_emp": {
            "scales": eb11_scales,
            "op_scales": eb11_op_scales,
            "records": eb11_records,
            "op_records": eb11_op_records,
            "volcanic_records": volc_eb11,
        },
        "marginal_components": marg_components,
        "stai_ablation": stai_ablation,
        "r2_vs_dr_leakage": r2_vs_dr,
        "end_to_end_latency": latency_e2e,
        "fixed_csep_1000": csep_out,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} in {time.time() - t0_all:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
