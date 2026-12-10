#!/usr/bin/env python3
"""Post-hoc exact-covariance controls & same-host CPU latency benchmark:
  1. 1,000-sim Zero-Drop CSEP (12x12 and 30x30 grids + joint space-magnitude L_sm) across
     ALL 249 sequences x 2 horizons for two exact-covariance controls on converged EB11_emp MAP:
       (i)  EB11_MAP_ZeroCov  — converged EB11_emp MAP point estimate (sigma = 0, zero covariance)
       (ii) EB11_MAP_QZSigma  — converged EB11_emp MAP with diagonal covariance set to
                                QuakeZero's exact per-sequence, per-parameter 5-seed mean sigma
     Writes: results/eb_covariance_controls.json
  2. Same-host 1-thread CPU end-to-end latency benchmark of QuakeZero, BranchingSpatialNeuralTPP,
     converged 200-iter EB11_emp, and 24-iter EB11_emp on the 3 benchmark sequences
     (SoCal 6h, SoCal 24h, Kaikoura 24h).
     Writes: results/cpu_latency_benchmark.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from quakezero.baselines import fit_sequence_eb_map
from quakezero.dataset import load_all_sequences
from quakezero.etas_core import default_init_theta, simulate_sequence_csep
from quakezero.model import QuakeZeroMeanEncoder, QuakeZeroSigmaHead, benchmark_end_to_end_latency
from quakezero.neural_tpp import BranchingSpatialNeuralTPP, build_causal_event_tensors

HORIZONS = {
    "H1_6h_72h": (0.25, 3.0),
    "H2_24h_7d": (1.0, 7.0),
}
IDX_EB11 = list(range(11))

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


def _fit_and_csep_task(task: tuple) -> tuple:
    """Fit converged EB11_emp MAP once for (h_name, seq_id) and run both covariance controls."""
    (
        h_name, seq_id, seq_idx, t_ctx, t_end,
        th_glob_list, sg_glob_list, scale_val, qz_sigma_list,
        n_sims, grid_sizes,
    ) = task
    torch.set_num_threads(1)
    s = _WORKER_SEQS[seq_id]
    s_np = _WORKER_SEQ_NP[seq_id]
    th0 = torch.tensor(th_glob_list, dtype=torch.float64)
    sg0 = torch.tensor(sg_glob_list, dtype=torch.float64)
    prec = (1.0 / torch.clamp(sg0, min=0.05) ** 2) * float(scale_val)

    th_map, _ = fit_sequence_eb_map(
        s, th0, prec, IDX_EB11, t_ctx,
        use_stai=True, compute_hessian=False,
        max_iter=200, tolerance_grad=1e-6, delta_clip=6.0,
    )
    th_np = th_map.detach().cpu().numpy().astype(np.float64)
    qz_sg_np = np.asarray(qz_sigma_list, dtype=np.float64)
    seed_i = 100 + int(seq_idx)

    out_zero = simulate_sequence_csep(
        s_np, th_np, t_ctx, t_end,
        n_sims=n_sims, use_stai=True,
        grid_sizes=grid_sizes, compute_space_mag_L=True,
        seed=seed_i, max_events_per_sim=2500,
    )
    out_zero["horizon"] = h_name
    out_zero["arm"] = "EB11_MAP_ZeroCov"
    out_zero["seq_id"] = seq_id
    out_zero["region"] = s["region"]

    out_qzsg = simulate_sequence_csep(
        s_np, th_np, t_ctx, t_end,
        n_sims=n_sims, use_stai=True,
        theta_sigma_np=qz_sg_np,
        grid_sizes=grid_sizes, compute_space_mag_L=True,
        seed=seed_i, max_events_per_sim=2500,
    )
    out_qzsg["horizon"] = h_name
    out_qzsg["arm"] = "EB11_MAP_QZSigma"
    out_qzsg["seq_id"] = seq_id
    out_qzsg["region"] = s["region"]

    return h_name, seq_id, out_zero, out_qzsg


def _detect_cpu_model() -> str:
    """Read exact CPU model string from /proc/cpuinfo on Linux, falling back to platform.processor()."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _benchmark_eb11_cpu_latency(
    seqs_by_id: dict[str, dict],
    p0: dict,
    eb_scales: dict,
    n_repeats: int = 5,
) -> dict:
    """Measure exact 1-thread CPU end-to-end latency of 200-iter converged vs 24-iter EB11_emp.

    Note: QuakeZero and BranchingSpatialNeuralTPP are timed with untrained weights (th_def, mu_z=0, sd_z=1;
    identical dense ops so timing is unaffected), and Neural TPP timing measures conditioning
    (causal tensor build + GRU + decode heads) only, excluding autoregressive forecast rollout.
    """
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    targets = [
        ("SoCal_6h", "SoCal_02_19920423_M6.1", "SoCal", "H1_6h_72h", 0.25),
        ("SoCal_24h", "SoCal_02_19920423_M6.1", "SoCal", "H2_24h_7d", 1.0),
        ("Kaikoura_24h", "NZ_GeoNet_18_20161113_M7.8", "NZ_GeoNet", "H2_24h_7d", 1.0),
    ]
    out = {
        "meta": {
            "label": "POST-HOC",
            "host_machine": platform.machine(),
            "host_platform": platform.platform(),
            "cpu_model": _detect_cpu_model(),
            "cpu_threads": 1,
            "n_repeats": n_repeats,
            "torch_version": torch.__version__,
            "timing_notes": "QuakeZero and BranchingSpatialNeuralTPP timed with untrained weights (th_def, mu_z=0, sd_z=1; identical dense arithmetic); Neural TPP timing covers conditioning (causal event tensors + GRU + decode heads) only, excluding forecast rollout.",
        },
        "quakezero_e2e": {},
        "branching_ntpp_e2e": {},
        "eb11_conv_200iter": {},
        "eb11_legacy_24iter": {},
        "same_host_ratios": {},
    }
    qz_models = [QuakeZeroMeanEncoder(in_dim=73, hidden=48, use_f2b=False, dropout=0.0, dtype=torch.float32).eval() for _ in range(3)]
    qz_sig = QuakeZeroSigmaHead(in_dim=73, hidden=32, dtype=torch.float32).eval()
    btpp = BranchingSpatialNeuralTPP(in_dim=10, hidden_dim=64, n_time_mix=16, dropout=0.0).to("cpu").float().eval()
    th_def = default_init_theta(device=torch.device("cpu"), dtype=torch.float64)
    mu_z = np.zeros(73, dtype=np.float32)
    sd_z = np.ones(73, dtype=np.float32)
    for lbl, sid, reg, h_name, t_ctx in targets:
        s = seqs_by_id[sid]
        th0 = torch.tensor(p0["loro_b0_stai_theta"][reg], dtype=torch.float64)
        sg0 = torch.tensor(p0["loro_b0_sigma_global"][reg], dtype=torch.float64)
        sc = float(eb_scales[reg][h_name])
        prec = (1.0 / torch.clamp(sg0, min=0.05) ** 2) * sc
        n_ctx = int(np.sum((s["t_days_np"] >= 0.0) & (s["t_days_np"] < t_ctx)))

        # 1) QuakeZero end-to-end 1-thread CPU
        qz_lat = benchmark_end_to_end_latency(qz_models, qz_sig, s, t_ctx, th_def, mu_z, sd_z, n_repeats=max(5, n_repeats * 4))
        out["quakezero_e2e"][lbl] = qz_lat

        # 2) BranchingSpatialNeuralTPP end-to-end 1-thread CPU
        with torch.no_grad():
            for _ in range(3):
                c = build_causal_event_tensors(s, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
                h0 = torch.tanh(btpp.init_h_net(c["static_ctx"])).view(1, 1, btpp.hidden_dim)
                hs, _ = btpp.gru(btpp.in_norm(c["feats"]).unsqueeze(0), h0)
                _ = btpp.decode_time_params(hs[:, -1, :])
                _ = btpp.decode_parent_params(hs[0])
                _ = btpp.decode_branch_space_params(hs[:, -1, :])
                _ = btpp.decode_mag_params(hs[:, -1, :])
            bt_ts = []
            for _ in range(max(10, n_repeats * 6)):
                t_b0 = time.perf_counter()
                c = build_causal_event_tensors(s, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
                h0 = torch.tanh(btpp.init_h_net(c["static_ctx"])).view(1, 1, btpp.hidden_dim)
                hs, _ = btpp.gru(btpp.in_norm(c["feats"]).unsqueeze(0), h0)
                _ = btpp.decode_time_params(hs[:, -1, :])
                _ = btpp.decode_parent_params(hs[0])
                _ = btpp.decode_branch_space_params(hs[:, -1, :])
                _ = btpp.decode_mag_params(hs[:, -1, :])
                bt_ts.append((time.perf_counter() - t_b0) * 1000.0)
        out["branching_ntpp_e2e"][lbl] = {
            "seq_id": sid,
            "n_ctx": int(len(c["feats"])),
            "median_ms": round(float(np.median(bt_ts)), 3),
            "p95_ms": round(float(np.percentile(bt_ts, 95)), 3),
        }

        for key_name, m_iter, tol_g, d_clip in [
            ("eb11_conv_200iter", 200, 1e-6, 6.0),
            ("eb11_legacy_24iter", 24, 1e-5, 3.5),
        ]:
            # Warmup 1 pass
            _, _, diag = fit_sequence_eb_map(
                s, th0, prec, IDX_EB11, t_ctx,
                use_stai=True, compute_hessian=True,
                max_iter=m_iter, tolerance_grad=tol_g, delta_clip=d_clip,
                return_diagnostics=True,
            )
            ts = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                fit_sequence_eb_map(
                    s, th0, prec, IDX_EB11, t_ctx,
                    use_stai=True, compute_hessian=True,
                    max_iter=m_iter, tolerance_grad=tol_g, delta_clip=d_clip,
                )
                ts.append((time.perf_counter() - t0) * 1000.0)
            out[key_name][lbl] = {
                "seq_id": sid,
                "n_ctx": n_ctx,
                "median_ms": round(float(np.median(ts)), 2),
                "mean_ms": round(float(np.mean(ts)), 2),
                "min_ms": round(float(np.min(ts)), 2),
                "max_ms": round(float(np.max(ts)), 2),
                "n_closure_evals": int(diag["n_closure_evals"]),
                "grad_norm": float(diag["grad_norm"]),
                "delta_bound_hit": bool(diag["delta_bound_hit"]),
                "hess_floor_hit": bool(diag["hess_floor_hit"]),
            }
        qz_med = float(out["quakezero_e2e"][lbl]["end_to_end_ms"]["median"])
        bt_med = float(out["branching_ntpp_e2e"][lbl]["median_ms"])
        eb200_med = float(out["eb11_conv_200iter"][lbl]["median_ms"])
        eb24_med = float(out["eb11_legacy_24iter"][lbl]["median_ms"])
        out["same_host_ratios"][lbl] = {
            "eb11_conv200_over_qz": round(eb200_med / qz_med, 2),
            "eb11_legacy24_over_qz": round(eb24_med / qz_med, 2),
            "eb11_conv200_over_legacy24": round(eb200_med / eb24_med, 2),
            "qz_over_branching_ntpp": round(qz_med / bt_med, 2),
        }
    torch.set_num_threads(prev_thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--upstream-p0", type=str, default="results/upstream/global_baselines.json")
    ap.add_argument("--upstream-p1", type=str, default="results/upstream/three_seed_fortify.json")
    ap.add_argument("--extra-seeds", type=str, default="results/extra_seeds_eval.json")
    ap.add_argument("--eb11-conv", type=str, default="results/eb11_converged.json")
    ap.add_argument("--out-csep", type=str, default="results/eb_covariance_controls.json")
    ap.add_argument("--out-latency", type=str, default="results/cpu_latency_benchmark.json")
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(4, min(128, os.cpu_count() or 16)))
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    p0 = json.loads(Path(args.upstream_p0).read_text())
    p1 = json.loads(Path(args.upstream_p1).read_text())
    qz_ex = json.loads(Path(args.extra_seeds).read_text())
    eb = json.loads(Path(args.eb11_conv).read_text())

    seqs = load_all_sequences(Path(args.data_dir))
    seqs_by_id = {s["seq_id"]: s for s in seqs}
    id_order = {s["seq_id"]: i for i, s in enumerate(seqs)}

    # Build QuakeZero exact per-sequence, per-parameter 5-seed mean sigma
    qz_sigma_5seed: dict[str, dict[str, list[float]]] = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        by_s: dict[str, list[list[float]]] = {}
        for sd in ["101", "202", "303"]:
            for r in p1["records_per_seed"][sd][h]["C1b_QuakeZero"]:
                by_s.setdefault(r["seq_id"], []).append(r["sigma"])
        for sd in ["404", "505"]:
            for r in qz_ex["records_per_seed"][sd][h]["C1b_QuakeZero"]:
                by_s.setdefault(r["seq_id"], []).append(r["sigma"])
        for sid, lst in by_s.items():
            assert len(lst) == 5, f"Expected 5 seeds for {h} {sid}"
            qz_sigma_5seed[h][sid] = np.mean(lst, axis=0).tolist()

    # 1. Latency benchmark (fast, exact same host)
    if not args.skip_latency:
        n_rep = 2 if args.smoke else 5
        lat = _benchmark_eb11_cpu_latency(seqs_by_id, p0, eb["scales"], n_repeats=n_rep)
        Path(args.out_latency).write_text(json.dumps(lat, indent=2))
        print(f"[1/2] Wrote {args.out_latency} ({time.time()-t0:.1f}s): conv200={lat['eb11_conv_200iter']}", flush=True)
    else:
        print(f"[1/2] Skipped latency (--skip-latency); reusing existing {args.out_latency}.", flush=True)

    # 2. Full 1,000-sim covariance controls across all 249 sequences x 2 horizons
    eval_seqs = seqs[:2] if args.smoke else seqs
    n_sims = 20 if args.smoke else args.n_sims
    workers = 2 if args.smoke else args.workers
    grid_sizes = (12, 30)

    tasks = []
    for h_name, (t_ctx, t_end) in HORIZONS.items():
        for s in eval_seqs:
            reg = s["region"]
            sid = s["seq_id"]
            tasks.append((
                h_name, sid, id_order[sid], t_ctx, t_end,
                p0["loro_b0_stai_theta"][reg],
                p0["loro_b0_sigma_global"][reg],
                eb["scales"][reg][h_name],
                qz_sigma_5seed[h_name][sid],
                n_sims, grid_sizes,
            ))

    print(f"[2/2] Running {len(tasks)} sequence tasks (x2 controls = {len(tasks)*2} CSEP evals, n_sims={n_sims}) on {workers} workers...", flush=True)
    res_map = {h: {"EB11_MAP_ZeroCov": [], "EB11_MAP_QZSigma": []} for h in HORIZONS}
    t_csep = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(args.data_dir,),
    ) as ex:
        for idx_done, (h_name, sid, out_z, out_q) in enumerate(ex.map(_fit_and_csep_task, tasks), 1):
            res_map[h_name]["EB11_MAP_ZeroCov"].append(out_z)
            res_map[h_name]["EB11_MAP_QZSigma"].append(out_q)
            if idx_done % 50 == 0 or idx_done == len(tasks):
                print(f"  done {idx_done}/{len(tasks)} ({time.time()-t_csep:.1f}s)", flush=True)

    for h in HORIZONS:
        for arm in ["EB11_MAP_ZeroCov", "EB11_MAP_QZSigma"]:
            res_map[h][arm].sort(key=lambda o: id_order[o["seq_id"]])

    payload = {
        "meta": {
            "label": "POST-HOC",
            "description": "Exact-covariance controls on converged EB11_emp MAP: (i) zero covariance (sigma=0), (ii) QuakeZero exact per-sequence per-parameter 5-seed mean diagonal sigma",
            "n_seqs": len(eval_seqs),
            "n_sims": n_sims,
            "grid_sizes": list(grid_sizes),
            "max_events_per_sim": 2500,
            "eb11_max_iter": 200,
            "eb11_tolerance_grad": 1e-6,
            "eb11_delta_clip": 6.0,
            "workers": workers,
            "smoke": bool(args.smoke),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "csep_results": res_map,
    }
    Path(args.out_csep).write_text(json.dumps(payload, indent=2))
    print(f"Saved {args.out_csep} ({time.time()-t0:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
