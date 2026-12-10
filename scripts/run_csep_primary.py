#!/usr/bin/env python3
"""Run 1,000-sim Posterior-Predictive Zero-Drop CSEP for 5-seed QuakeZero ensemble
(using the 5-seed mean theta & sigma across seeds [101, 202, 303, 404, 505]) to verify
zero single-seed selection bias against the initial seed-101 CSEP result.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from quakezero.dataset import DEFAULT_DATA_DIR, load_all_sequences
from quakezero.etas_core import simulate_sequence_csep

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
HORIZONS = {
    "H1_6h_72h": (0.25, 3.0),
    "H2_24h_7d": (1.0, 7.0),
}

_SEQ_MAP = None


def _init_worker(seq_map):
    global _SEQ_MAP
    _SEQ_MAP = seq_map


def _worker(task: dict) -> dict:
    res = simulate_sequence_csep(
        seq_np=_SEQ_MAP[task["seq_id"]],
        theta_np=np.array(task["theta"], dtype=np.float64),
        t_start=task["t_start"],
        t_end=task["t_end"],
        n_sims=task["n_sims"],
        use_stai=True,
        f2b_np=None,
        theta_sigma_np=np.array(task["sigma"], dtype=np.float64),
        seed=task["seed"],
    )
    return {
        "horizon": task["horizon"],
        "arm": "C1b_QuakeZero_5SeedMean",
        "seq_id": task["seq_id"],
        "region": task["region"],
        **res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-p1", type=str, default=str(RESULTS_DIR / "upstream" / "three_seed_fortify.json"))
    ap.add_argument("--extra-qz", type=str, default=str(RESULTS_DIR / "extra_seeds_eval.json"))
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--n-workers", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    n_workers = args.n_workers if args.n_workers > 0 else max(1, (os.cpu_count() or 8))
    p1 = json.loads(Path(args.upstream_p1).read_text())
    ex = json.loads(Path(args.extra_qz).read_text())
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    seq_map = {
        s["seq_id"]: {
            "t_days": s["t_days_np"],
            "xy_km": s["xy_km_np"],
            "dm": s["dm_np"],
            "mu_pre_day": s["mu_pre_day"],
            "radius_km": s["radius_km"],
            "pre_bg_xy": s["pre_bg_xy"],
        }
        for s in seqs
    }

    all_outs = []
    summary = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(seq_map,)) as pool:
        for h_idx, (h_name, (t_ctx, t_end)) in enumerate(HORIZONS.items()):
            by_seq: dict[str, list[dict]] = {}
            for s_str in ["101", "202", "303"]:
                for rec in p1["records_per_seed"][s_str][h_name]["C1b_QuakeZero"]:
                    by_seq.setdefault(rec["seq_id"], []).append(rec)
            for s_str in ["404", "505"]:
                for rec in ex["records_per_seed"][s_str][h_name]["C1b_QuakeZero"]:
                    by_seq.setdefault(rec["seq_id"], []).append(rec)

            tasks = []
            for s_idx, seq_id in enumerate(sorted(by_seq.keys())):
                lst = by_seq[seq_id]
                assert len(lst) == 5, f"Expected 5 seeds for {seq_id}, got {len(lst)}"
                th_mean = np.mean([r["theta"] for r in lst], axis=0).tolist()
                sig_mean = np.mean([r["sigma"] for r in lst], axis=0).tolist()
                tasks.append({
                    "horizon": h_name,
                    "seq_id": seq_id,
                    "region": lst[0]["region"],
                    "theta": th_mean,
                    "sigma": sig_mean,
                    "t_start": t_ctx,
                    "t_end": t_end,
                    "n_sims": args.n_sims,
                    "seed": 60000 + h_idx * 5000 + s_idx,
                })

            ta = time.time()
            sub = list(pool.map(_worker, tasks, chunksize=2))
            all_outs.extend(sub)
            by_r: dict[str, list[dict]] = {}
            for o in sub:
                by_r.setdefault(o["region"], []).append(o)
            sub_act = [o for o in sub if o["n_obs"] >= 5]
            summary[h_name] = {
                "n_seqs": len(sub),
                "n_sims": args.n_sims,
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
            print(
                f"[CSEP 5-SEED {h_name}] 4-test={summary[h_name]['combined_4test']*100:.2f}% "
                f"(N={summary[h_name]['N_pass']*100:.1f} S={summary[h_name]['S_pass']*100:.1f} "
                f"M={summary[h_name]['M_pass']*100:.1f} L={summary[h_name]['L_pass']*100:.1f}) "
                f"drop={summary[h_name]['n_obs_dropped_inf']} ({time.time()-ta:.1f}s)",
                flush=True,
            )

    out_path = RESULTS_DIR / "csep_v1_baseline.json"
    out_path.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "n_sims": args.n_sims,
        "n_workers": n_workers,
        "summary": summary,
        "per_sequence": all_outs,
    }, indent=2))
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
