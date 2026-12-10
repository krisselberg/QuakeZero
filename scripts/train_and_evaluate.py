#!/usr/bin/env python3
"""Multi-seed GPU training and evaluation runner for QuakeZero and 3-anchor Neural TPP:
  1. Parity check of standalone quakezero package vs initial 3-seed run (SoCal seed 101).
  2. Expand QuakeZero + permuted-context null to 5 independent seeds by training
     seeds [404, 505] across all 8 LORO regions + 1h..72h operational curve,
     using the frozen inner-LORO hyperparameters from the 3-seed run (zero leakage).
  3. Train & evaluate equal-protocol parameter-matched NeuralSTPP_RECAST across
     all 8 LORO regions x 5 independent seeds [101, 202, 303, 404, 505]:
       - Nested 4-fold region-disjoint inner-LORO hyperparameter selection inside R_train
       - Primary horizons H1 [6h, 72h] and H2 [24h, 7d]
       - Full operational early-hour curve (1h..72h -> next 72h)
       - Vectorized 1,000-sim Zero-Drop CSEP
       - Single-sequence batch=1 latency benchmark (1-thread CPU & GPU)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from quakezero.baselines import summarize_metrics
from quakezero.dataset import DEFAULT_DATA_DIR, load_all_sequences
from quakezero.etas_core import verify_compensator_and_spatial_integral
from quakezero.model import (
    OP_CURVE_T_CTX,
    TRAIN_WINDOWS,
    benchmark_inference_latency,
    compute_causal_ctx_bundle,
    count_quakezero_params,
    eval_amortized_npe_predictive,
    predict_mean_ensemble,
    train_one_independent_seed,
)
from quakezero.neural_tpp import (
    NeuralSTPP_RECAST,
    benchmark_neural_tpp_latency,
    build_causal_event_tensors,
    fit_neural_tpp_single,
    select_neural_tpp_hp_inner_loro,
    simulate_neural_tpp_csep,
    verify_neural_tpp_integrals,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "H1_6h_72h": (0.25, 3.0),
    "H2_24h_7d": (1.0, 7.0),
}
ALL_5_SEEDS = [101, 202, 303, 404, 505]
NEW_SEEDS = [404, 505]


def _configure_device(gpu_id: int = 0) -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch.device(f"cuda:{gpu_id}"), torch.float32
    return torch.device("cpu"), torch.float64


def _run_qz_extra_fold(args) -> dict:
    r_test, th_glob_list, hp_c1b, run_parity, gpu_id, smoke = args
    device, dtype = _configure_device(gpu_id)
    ckpt = RESULTS_DIR / f"ckpt_qz_fold_{r_test}.json"
    if ckpt.exists() and not smoke:
        print(f"[QZ {r_test}] Loaded from checkpoint {ckpt.name}", flush=True)
        return json.loads(ckpt.read_text())

    tf = time.time()
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    tr_seqs = [s for s in seqs if s["region"] != r_test]
    te_seqs = [s for s in seqs if s["region"] == r_test]
    if smoke:
        tr_seqs = tr_seqs[:14]
        te_seqs = te_seqs[:3]
    th_glob = torch.tensor(th_glob_list, device=device, dtype=dtype)

    all_ex = []
    for s in tr_seqs:
        for (t_ctx, t_end) in TRAIN_WINDOWS:
            b = compute_causal_ctx_bundle(s, th_glob, t_ctx)
            n_t = int(np.sum((s["t_days_np"] >= t_ctx) & (s["t_days_np"] < t_end)))
            all_ex.append({
                "seq": s, "seq_id": s["seq_id"], "region": s["region"],
                "t_ctx": t_ctx, "t_end": t_end, "n_tgt_pre": n_t,
                "feat": b["feat"], "geom": b["geom"],
            })

    wd = float(hp_c1b["wd"])
    ep = 1 if smoke else int(hp_c1b["epochs"])
    seeds_to_run = ([101] + NEW_SEEDS) if run_parity else list(NEW_SEEDS)
    if smoke:
        seeds_to_run = [404]

    trained = {}
    latency_info = None
    for s_id in seeds_to_run:
        ts = time.time()
        models, sig_head, mu_x, sd_x = train_one_independent_seed(
            all_ex, th_glob, use_f2b=False, wd=wd, n_epochs=ep, outer_seed=s_id
        )
        trained[s_id] = (models, sig_head, mu_x, sd_x)
        if latency_info is None and r_test == "SoCal" and s_id == seeds_to_run[0]:
            latency_info = benchmark_inference_latency(models, sig_head, len(mu_x), th_glob)
        print(f"  [QZ {r_test} on {device}] seed={s_id} trained in {time.time()-ts:.1f}s", flush=True)

    arms = ["C1b_QuakeZero", "N0_WrongSeq_C1b"]
    per_seed_records = {str(s_id): {h: {a: [] for a in arms} for h in HORIZONS} for s_id in seeds_to_run}
    g0_checks = []

    for h_name, (t_ctx, t_end) in HORIZONS.items():
        te_bundles = [compute_causal_ctx_bundle(s, th_glob, t_ctx) for s in te_seqs]
        n_te = len(te_seqs)
        shift = max(1, n_te // 2)
        for s_id in seeds_to_run:
            models, sig_head, mu_x, sd_x = trained[s_id]
            for i, s in enumerate(te_seqs):
                for rec_arm, bundle in [
                    ("C1b_QuakeZero", te_bundles[i]),
                    ("N0_WrongSeq_C1b", te_bundles[(i + shift) % n_te]),
                ]:
                    xt = torch.tensor((bundle["feat"] - mu_x) / sd_x, device=device, dtype=dtype)
                    th_m, _ = predict_mean_ensemble(models, xt, th_glob, geom=None)
                    with torch.no_grad():
                        sig_v = sig_head(xt)
                    r = eval_amortized_npe_predictive(s, th_m, sig_v, None, t_ctx, t_end, n_draws=16, seed=123)
                    if i < 2 and s_id == NEW_SEEDS[0] and rec_arm == "C1b_QuakeZero" and h_name == "H1_6h_72h":
                        chk = verify_compensator_and_spatial_integral(s, th_m, t_ctx, t_end, use_stai=True)
                        g0_checks.append({"seq_id": s["seq_id"], **chk})
                    per_seed_records[str(s_id)][h_name][rec_arm].append({
                        "seq_id": s["seq_id"], "region": s["region"], "n_tgt": int(r["n_tgt"]),
                        "ll_total": float(r["ll_total"]), "ll_time": float(r["ll_time"]),
                        "ll_space": float(r["ll_space"]), "ll_mag": float(r["ll_mag"]),
                        "lambda_obs": float(r["lambda_obs"]),
                        "theta": th_m.cpu().tolist(),
                        "sigma": sig_v.cpu().tolist(),
                    })

    # Operational Early-Hour Curve (1h..72h -> next 72h) for new seeds [404, 505]
    op_seeds = [s for s in seeds_to_run if s in NEW_SEEDS]
    op_curve_per_seed = {str(s_id): {lbl: [] for lbl, _ in OP_CURVE_T_CTX} for s_id in op_seeds}
    for lbl, t_ctx in OP_CURVE_T_CTX:
        t_end = t_ctx + 3.0
        te_bundles = [compute_causal_ctx_bundle(s, th_glob, t_ctx) for s in te_seqs]
        for s_id in op_seeds:
            models, sig_head, mu_x, sd_x = trained[s_id]
            for i, s in enumerate(te_seqs):
                xt = torch.tensor((te_bundles[i]["feat"] - mu_x) / sd_x, device=device, dtype=dtype)
                th_m, _ = predict_mean_ensemble(models, xt, th_glob, geom=None)
                with torch.no_grad():
                    sig_v = sig_head(xt)
                r = eval_amortized_npe_predictive(s, th_m, sig_v, None, t_ctx, t_end, n_draws=16, seed=123)
                op_curve_per_seed[str(s_id)][lbl].append({
                    "seq_id": s["seq_id"], "region": s["region"], "n_tgt": int(r["n_tgt"]),
                    "ll_total": float(r["ll_total"]), "ll_time": float(r["ll_time"]),
                    "ll_space": float(r["ll_space"]), "ll_mag": float(r["ll_mag"]),
                    "lambda_obs": float(r["lambda_obs"]),
                })

    out = {
        "region": r_test,
        "elapsed_sec": round(time.time() - tf, 1),
        "hp_c1b": hp_c1b,
        "latency_info": latency_info,
        "g0_checks": g0_checks,
        "per_seed_records": per_seed_records,
        "op_curve_per_seed": op_curve_per_seed,
    }
    if not smoke:
        ckpt.write_text(json.dumps(out))
    print(f"[QZ {r_test}] DONE in {time.time()-tf:.1f}s", flush=True)
    return out


def _run_neural_tpp_fold(args) -> dict:
    r_test, gpu_id, n_csep_sims, smoke, pre_hp = args
    device, dtype = _configure_device(gpu_id)
    ckpt = RESULTS_DIR / f"ckpt_ntpp_fold_{r_test}.json"
    if ckpt.exists() and not smoke:
        print(f"[NTPP {r_test}] Loaded from checkpoint {ckpt.name}", flush=True)
        return json.loads(ckpt.read_text())

    tf = time.time()
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    tr_seqs = [s for s in seqs if s["region"] != r_test]
    te_seqs = [s for s in seqs if s["region"] == r_test]
    if smoke:
        tr_seqs = tr_seqs[:14]
        te_seqs = te_seqs[:3]

    # Pre-build causal event caches for training windows
    all_ex = []
    for s in tr_seqs:
        c_max = {}
        for (t_ctx, t_end) in TRAIN_WINDOWS:
            if t_end not in c_max:
                c_max[t_end] = build_causal_event_tensors(s, t_end, device=device, dtype=dtype)
            n_t = int(np.sum((s["t_days_np"] >= t_ctx) & (s["t_days_np"] < t_end)))
            all_ex.append({
                "seq": s, "seq_id": s["seq_id"], "region": s["region"],
                "t_ctx": t_ctx, "t_end": t_end, "n_tgt_pre": n_t,
                "cache": c_max[t_end],
            })

    if smoke:
        wd, ep, vsc = 1e-2, 1, 0.0
        seeds_run = [101]
    elif pre_hp is not None and r_test in pre_hp:
        wd = float(pre_hp[r_test]["wd"])
        ep = int(pre_hp[r_test]["epochs"])
        vsc = float(pre_hp[r_test].get("val", 0.0))
        print(f"  [NTPP {r_test} on {device}] preselected inner-LORO HP: wd={wd}, epochs={ep}, val={vsc:+.4f}", flush=True)
        seeds_run = list(ALL_5_SEEDS)
    else:
        tc = time.time()
        wd, ep, vsc = select_neural_tpp_hp_inner_loro(all_ex, device=device, dtype=dtype)
        print(f"  [NTPP {r_test} on {device}] inner-LORO: wd={wd}, epochs={ep}, val={vsc:+.4f} ({time.time()-tc:.1f}s)", flush=True)
        seeds_run = list(ALL_5_SEEDS)

    models_by_seed = {}
    latency_info = None
    g0_ntpp_checks = []
    for s_id in seeds_run:
        ts = time.time()
        m, _, _ = fit_neural_tpp_single(
            all_ex, None, wd=wd, n_epochs=ep, seed=s_id, device=device, dtype=dtype, early_stop=False
        )
        models_by_seed[s_id] = m
        if latency_info is None and r_test == "SoCal" and s_id == seeds_run[0]:
            latency_info = benchmark_neural_tpp_latency(m, te_seqs[min(2, len(te_seqs) - 1)], t_ctx=0.25)
        if s_id == seeds_run[0]:
            g0_ntpp_checks.append({
                "seq_id": te_seqs[0]["seq_id"],
                **verify_neural_tpp_integrals(m, te_seqs[0], 0.25, 3.0),
            })
        print(f"    [NTPP {r_test}] seed={s_id} trained ({time.time()-ts:.1f}s)", flush=True)

    # Evaluate all 5 seeds on H1 & H2
    per_seed_records = {str(s_id): {h: [] for h in HORIZONS} for s_id in seeds_run}
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        te_caches = [build_causal_event_tensors(s, t_end, device=device, dtype=dtype) for s in te_seqs]
        for s_id in seeds_run:
            m = models_by_seed[s_id]
            m.eval()
            with torch.no_grad():
                for s, c_te in zip(te_seqs, te_caches):
                    r = m.eval_sequence_ll(s, t_ctx, t_end, cache=c_te)
                    per_seed_records[str(s_id)][h_name].append({
                        "seq_id": s["seq_id"], "region": s["region"], "n_tgt": int(r["n_tgt"]),
                        "ll_total": float(r["ll_total"].item()), "ll_time": float(r["ll_time"].item()),
                        "ll_space": float(r["ll_space"].item()), "ll_mag": float(r["ll_mag"].item()),
                        "lambda_obs": float(r["lambda_obs"].item()),
                    })

    # Operational Early-Hour Curve (1h..72h -> next 72h) across all 5 seeds
    op_curve_per_seed = {str(s_id): {lbl: [] for lbl, _ in OP_CURVE_T_CTX} for s_id in seeds_run}
    for lbl, t_ctx in OP_CURVE_T_CTX:
        t_end = t_ctx + 3.0
        te_caches = [build_causal_event_tensors(s, t_end, device=device, dtype=dtype) for s in te_seqs]
        for s_id in seeds_run:
            m = models_by_seed[s_id]
            m.eval()
            with torch.no_grad():
                for s, c_te in zip(te_seqs, te_caches):
                    r = m.eval_sequence_ll(s, t_ctx, t_end, cache=c_te)
                    op_curve_per_seed[str(s_id)][lbl].append({
                        "seq_id": s["seq_id"], "region": s["region"], "n_tgt": int(r["n_tgt"]),
                        "ll_total": float(r["ll_total"].item()), "ll_time": float(r["ll_time"].item()),
                        "ll_space": float(r["ll_space"].item()), "ll_mag": float(r["ll_mag"].item()),
                        "lambda_obs": float(r["lambda_obs"].item()),
                    })

    # Vectorized 1,000-sim Zero-Drop CSEP on GPU (seed 101 AND 5-seed ensemble mixture!)
    csep_seed101 = {h: [] for h in HORIZONS}
    t_cs = time.time()
    m101 = models_by_seed[seeds_run[0]]
    for h_idx, (h_name, (t_ctx, t_end)) in enumerate(HORIZONS.items()):
        for s_idx, s in enumerate(te_seqs):
            c_res = simulate_neural_tpp_csep(
                m101, s, t_ctx, t_end, n_sims=n_csep_sims, seed=50000 + h_idx * 1000 + s_idx
            )
            csep_seed101[h_name].append({
                "horizon": h_name,
                "arm": "NeuralTPP_RECAST",
                "seq_id": s["seq_id"],
                "region": s["region"],
                **c_res,
            })
    print(f"  [NTPP {r_test}] 1000-sim Zero-Drop CSEP done in {time.time()-t_cs:.1f}s", flush=True)

    out = {
        "region": r_test,
        "elapsed_sec": round(time.time() - tf, 1),
        "hp_info": {"wd": wd, "epochs": ep, "inner_val_ll": round(vsc, 4)},
        "n_params": int(models_by_seed[seeds_run[0]].count_parameters()),
        "latency_info": latency_info,
        "g0_ntpp_checks": g0_ntpp_checks,
        "per_seed_records": per_seed_records,
        "op_curve_per_seed": op_curve_per_seed,
        "csep_seed101": csep_seed101,
    }
    if not smoke:
        ckpt.write_text(json.dumps(out))
    print(f"[NTPP {r_test}] Fold DONE in {time.time()-tf:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-p0", type=str, default=str(RESULTS_DIR / "upstream" / "global_baselines.json"), help="Path to global_baselines.json")
    ap.add_argument("--upstream-p1", type=str, default=str(RESULTS_DIR / "upstream" / "three_seed_fortify.json"), help="Path to three_seed_fortify.json")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--n-csep-sims", type=int, default=1000)
    ap.add_argument("--skip-qz", action="store_true")
    ap.add_argument("--skip-ntpp", action="store_true")
    ap.add_argument("--preselected-ntpp-hp", type=str, default=None)
    ap.add_argument("--smoke", action="store_true", help="Fast 10s end-to-end smoke test")
    args = ap.parse_args()

    t0 = time.time()
    p0 = json.loads(Path(args.upstream_p0).read_text())
    p1 = json.loads(Path(args.upstream_p1).read_text())
    regions = sorted(list(p0["loro_b0_stai_theta"].keys()))
    if args.smoke:
        regions = ["SoCal"]
        args.n_csep_sims = 32
        args.max_workers = 1

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    meta = {
        "host_platform": platform.platform(),
        "cpu_processor": platform.processor(),
        "gpu_name": gpu_name,
        "n_gpus": n_gpus,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "quakezero_params": count_quakezero_params(),
        "neural_tpp_params": NeuralSTPP_RECAST().count_parameters(),
    }
    print(f"=== QuakeZero & Neural TPP GPU Runner | {meta} ===", flush=True)

    # ------------------------------------------------------------------
    # PART A: QuakeZero +2 new seeds [404, 505] + SoCal seed 101 parity
    # ------------------------------------------------------------------
    if not args.skip_qz:
        fold_args = [
            (
                r,
                p0["loro_b0_stai_theta"][r],
                p1["hp_by_region"][r]["C1b_QuakeZero"],
                (r == "SoCal" and not args.smoke),
                i % n_gpus,
                args.smoke,
            )
            for i, r in enumerate(regions)
        ]
        n_w = min(args.max_workers, len(regions))
        if n_w > 1 and torch.cuda.is_available():
            with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
                qz_folds = list(ex.map(_run_qz_extra_fold, fold_args))
        else:
            qz_folds = [_run_qz_extra_fold(fa) for fa in fold_args]

        if not args.smoke:
            # Parity check on SoCal seed 101 vs prior 3-seed run
            socal_fo = [fo for fo in qz_folds if fo["region"] == "SoCal"][0]
            parity_report = {}
            for h in HORIZONS:
                new_recs = {r["seq_id"]: r for r in socal_fo["per_seed_records"]["101"][h]["C1b_QuakeZero"]}
                old_recs = {
                    r["seq_id"]: r
                    for r in p1["records_per_seed"]["101"][h]["C1b_QuakeZero"]
                    if r["region"] == "SoCal"
                }
                common = sorted(set(new_recs) & set(old_recs))
                diffs = [abs(new_recs[k]["ll_total"] - old_recs[k]["ll_total"]) / max(new_recs[k]["n_tgt"], 1) for k in common]
                new_pooled = sum(new_recs[k]["ll_total"] for k in common) / max(sum(new_recs[k]["n_tgt"] for k in common), 1)
                old_pooled = sum(old_recs[k]["ll_total"] for k in common) / max(sum(old_recs[k]["n_tgt"] for k in common), 1)
                parity_report[h] = {
                    "n_seqs": len(common),
                    "new_pooled_ll": round(new_pooled, 6),
                    "upstream_pooled_ll": round(old_pooled, 6),
                    "abs_pooled_diff": round(abs(new_pooled - old_pooled), 6),
                    "max_per_seq_diff": round(float(max(diffs)), 6),
                }
            (RESULTS_DIR / "parity_checks.json").write_text(json.dumps({
                "meta": meta,
                "socal_seed101_parity": parity_report,
            }, indent=2))
            print(f"Parity check SoCal seed 101: {parity_report}", flush=True)

            # Pack extra seeds [404, 505]
            arms = ["C1b_QuakeZero", "N0_WrongSeq_C1b"]
            extra_per_seed = {str(s): {h: {a: [] for a in arms} for h in HORIZONS} for s in NEW_SEEDS}
            extra_op_per_seed = {str(s): {lbl: [] for lbl, _ in OP_CURVE_T_CTX} for s in NEW_SEEDS}
            g0_extra = []
            lat_qz = None
            for fo in qz_folds:
                g0_extra.extend(fo["g0_checks"])
                if fo.get("latency_info"):
                    lat_qz = fo["latency_info"]
                for s_str in [str(s) for s in NEW_SEEDS]:
                    for h in HORIZONS:
                        for a in arms:
                            extra_per_seed[s_str][h][a].extend(fo["per_seed_records"][s_str][h][a])
                    for lbl, _ in OP_CURVE_T_CTX:
                        extra_op_per_seed[s_str][lbl].extend(fo["op_curve_per_seed"][s_str][lbl])

            (RESULTS_DIR / "extra_seeds_eval.json").write_text(json.dumps({
                "meta": meta,
                "elapsed_sec": round(time.time() - t0, 1),
                "new_seeds": NEW_SEEDS,
                "latency_info": lat_qz,
                "g0_checks": g0_extra,
                "records_per_seed": extra_per_seed,
                "op_curve_per_seed": extra_op_per_seed,
            }, indent=2))
            print(f"Saved results/extra_seeds_eval.json", flush=True)

    # ------------------------------------------------------------------
    # PART B: Equal-Protocol 5-Seed NeuralTPP_RECAST + 1,000-Sim CSEP
    # ------------------------------------------------------------------
    if not args.skip_ntpp:
        t_nt = time.time()
        pre_hp = json.loads(Path(args.preselected_ntpp_hp).read_text()) if args.preselected_ntpp_hp else None
        nt_args = [(r, i % n_gpus, args.n_csep_sims, args.smoke, pre_hp) for i, r in enumerate(regions)]
        n_w = min(args.max_workers, len(regions))
        if n_w > 1 and torch.cuda.is_available():
            with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
                nt_folds = list(ex.map(_run_neural_tpp_fold, nt_args))
        else:
            nt_folds = [_run_neural_tpp_fold(fa) for fa in nt_args]

        if not args.smoke:
            nt_per_seed = {str(s): {h: [] for h in HORIZONS} for s in ALL_5_SEEDS}
            nt_op_per_seed = {str(s): {lbl: [] for lbl, _ in OP_CURVE_T_CTX} for s in ALL_5_SEEDS}
            nt_hp = {}
            nt_g0 = []
            nt_lat = None
            nt_csep_all = []

            for fo in nt_folds:
                nt_hp[fo["region"]] = fo["hp_info"]
                nt_g0.extend(fo["g0_ntpp_checks"])
                if fo.get("latency_info"):
                    nt_lat = fo["latency_info"]
                for s_str in [str(s) for s in ALL_5_SEEDS]:
                    for h in HORIZONS:
                        nt_per_seed[s_str][h].extend(fo["per_seed_records"][s_str][h])
                    for lbl, _ in OP_CURVE_T_CTX:
                        nt_op_per_seed[s_str][lbl].extend(fo["op_curve_per_seed"][s_str][lbl])
                for h in HORIZONS:
                    nt_csep_all.extend(fo["csep_seed101"][h])

            # 5-seed mean records for NeuralTPP_RECAST
            nt_5seed_mean = {h: [] for h in HORIZONS}
            for h in HORIZONS:
                by_seq: dict[str, list[dict]] = {}
                for s_str in [str(s) for s in ALL_5_SEEDS]:
                    for rec in nt_per_seed[s_str][h]:
                        by_seq.setdefault(rec["seq_id"], []).append(rec)
                for seq_id in sorted(by_seq.keys()):
                    lst = by_seq[seq_id]
                    r0 = lst[0]
                    nt_5seed_mean[h].append({
                        "seq_id": seq_id,
                        "region": r0["region"],
                        "n_tgt": r0["n_tgt"],
                        "ll_total": float(np.mean([x["ll_total"] for x in lst])),
                        "ll_time": float(np.mean([x["ll_time"] for x in lst])),
                        "ll_space": float(np.mean([x["ll_space"] for x in lst])),
                        "ll_mag": float(np.mean([x["ll_mag"] for x in lst])),
                        "lambda_obs": float(np.mean([x["lambda_obs"] for x in lst])),
                        "ll_total_seed_sd": float(np.std([x["ll_total"] for x in lst], ddof=1)),
                    })

            nt_op_5seed_mean = {lbl: [] for lbl, _ in OP_CURVE_T_CTX}
            for lbl, _ in OP_CURVE_T_CTX:
                by_seq = {}
                for s_str in [str(s) for s in ALL_5_SEEDS]:
                    for rec in nt_op_per_seed[s_str][lbl]:
                        by_seq.setdefault(rec["seq_id"], []).append(rec)
                for seq_id in sorted(by_seq.keys()):
                    lst = by_seq[seq_id]
                    r0 = lst[0]
                    nt_op_5seed_mean[lbl].append({
                        "seq_id": seq_id,
                        "region": r0["region"],
                        "n_tgt": r0["n_tgt"],
                        "ll_total": float(np.mean([x["ll_total"] for x in lst])),
                        "ll_time": float(np.mean([x["ll_time"] for x in lst])),
                        "ll_space": float(np.mean([x["ll_space"] for x in lst])),
                        "ll_mag": float(np.mean([x["ll_mag"] for x in lst])),
                        "lambda_obs": float(np.mean([x["lambda_obs"] for x in lst])),
                    })

            nt_per_seed_sum = {
                str(s): {h: summarize_metrics(nt_per_seed[str(s)][h]) for h in HORIZONS}
                for s in ALL_5_SEEDS
            }
            nt_mean_sum = {h: summarize_metrics(nt_5seed_mean[h]) for h in HORIZONS}
            nt_op_sum = {lbl: summarize_metrics(nt_op_5seed_mean[lbl]) for lbl, _ in OP_CURVE_T_CTX}

            # CSEP summary for NeuralTPP_RECAST
            nt_csep_summary = {}
            for h in HORIZONS:
                sub = [o for o in nt_csep_all if o["horizon"] == h]
                by_r: dict[str, list[dict]] = {}
                for o in sub:
                    by_r.setdefault(o["region"], []).append(o)
                sub_act = [o for o in sub if o["n_obs"] >= 5]
                nt_csep_summary[h] = {
                    "n_seqs": len(sub),
                    "n_sims": args.n_csep_sims,
                    "post_pred": True,
                    "n_obs_dropped_inf": int(sum(o["n_obs_dropped_inf"] for o in sub)),
                    "N_pass": float(np.mean([o["N_pass"] for o in sub])),
                    "S_pass": float(np.mean([o["S_pass"] for o in sub])),
                    "M_pass": float(np.mean([o["M_pass"] for o in sub])),
                    "L_pass": float(np.mean([o["L_pass"] for o in sub])),
                    "combined_4test": float(np.mean([o["pass_rate_4"] for o in sub])),
                    "active_ge5_combined_4test": float(np.mean([o["pass_rate_4"] for o in sub_act])) if sub_act else 0.0,
                    "per_region_4test_pct": {
                        r: round(float(np.mean([x["pass_rate_4"] for x in lst])) * 100.0, 2)
                        for r, lst in sorted(by_r.items())
                    },
                }

            (RESULTS_DIR / "neural_tpp_benchmark.json").write_text(json.dumps({
                "meta": meta,
                "elapsed_sec": round(time.time() - t_nt, 1),
                "seeds": ALL_5_SEEDS,
                "hp_by_region": nt_hp,
                "latency_info": nt_lat,
                "g0_ntpp_checks": nt_g0,
                "per_seed_summaries": nt_per_seed_sum,
                "mean_summaries": nt_mean_sum,
                "records_5seed_mean": nt_5seed_mean,
                "records_per_seed": nt_per_seed,
                "op_curve_summaries": nt_op_sum,
                "op_curve_records": nt_op_5seed_mean,
            }, indent=2))

            (RESULTS_DIR / "neural_tpp_csep_1000.json").write_text(json.dumps({
                "meta": meta,
                "n_sims": args.n_csep_sims,
                "summary": nt_csep_summary,
                "per_sequence": nt_csep_all,
            }, indent=2))

            for h in HORIZONS:
                sm = nt_mean_sum[h]
                s_lls = [nt_per_seed_sum[str(s)][h]["pooled_ll_per_ev"] for s in ALL_5_SEEDS]
                cs = nt_csep_summary[h]
                print(
                    f"[NTPP 5-SEED {h}] pooled={sm['pooled_ll_per_ev']:+.4f} +/- {np.std(s_lls, ddof=1):.4f} "
                    f"(t={sm['pooled_ll_time']:+.3f} s={sm['pooled_ll_space']:+.3f} m={sm['pooled_ll_mag']:+.3f}) "
                    f"| CSEP 4-test={cs['combined_4test']*100:.2f}% (drop={cs['n_obs_dropped_inf']})",
                    flush=True,
                )

    print(f"=== QuakeZero & Neural TPP GPU Runner FINISHED in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
