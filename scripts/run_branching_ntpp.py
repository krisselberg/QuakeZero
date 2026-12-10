#!/usr/bin/env python3
"""Post-hoc GPU runner for BranchingSpatialNeuralTPP.

Replaces the 3-anchor spatial shortcut with a learned-weight sum of Lomax kernels
over ALL strictly causal past events j < i + KDE background, trained under the
EXACT same strict 8-region LORO, 4-fold nested inner-LORO hyperparameter tuning
(wd in [1e-4, 1e-3, 1e-2], uncapped max_epochs=40, patience=5), and 5 independent
seeds [101, 202, 303, 404, 505], plus paired 12x12 & 30x30 1,000-sim Zero-Drop CSEP
(true 5-seed mixture 200 sims/seed x 5 = 1,000) and same-host 1-thread CPU latency.

Supports multi-GPU sharding via --rank / --world-size for parallel runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from quakezero.dataset import load_all_sequences
from quakezero.etas_core import SM_MAG_EDGES, evaluate_csep_from_sims
from quakezero.model import TRAIN_WINDOWS
from quakezero.neural_tpp import (
    BranchingSpatialNeuralTPP,
    build_causal_event_tensors,
    fit_neural_tpp_single,
    select_neural_tpp_hp_inner_loro,
    simulate_branching_neural_tpp_mixture_csep,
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
SEEDS_5 = [101, 202, 303, 404, 505]


@torch.no_grad()
def _eval_model_on_seqs(model: BranchingSpatialNeuralTPP, seqs: list[dict], t_start: float, t_end: float, device, dtype) -> list[dict]:
    model.eval()
    recs = []
    for s in seqs:
        cache = build_causal_event_tensors(s, t_end, device=device, dtype=dtype)
        r = model.eval_sequence_ll(s, t_start, t_end, cache=cache)
        recs.append({
            "seq_id": s["seq_id"],
            "region": s["region"],
            "n_tgt": int(r["n_tgt"]),
            "ll_total": float(r["ll_total"].item()),
            "ll_time": float(r["ll_time"].item()),
            "ll_space": float(r["ll_space"].item()),
            "ll_mag": float(r["ll_mag"].item()),
            "lambda_obs": float(r["lambda_obs"].item()),
        })
    return recs


@torch.no_grad()
def _simulate_5seed_mixture_csep(
    models: list[BranchingSpatialNeuralTPP],
    seq: dict,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    seed: int = 42,
) -> dict:
    """True 5-seed mixture CSEP (200 sims per seed = 1,000 sims) on both 12x12 and 30x30 grids.

    Delegates directly to quakezero.neural_tpp.simulate_branching_neural_tpp_mixture_csep
    (single source of truth shared with unit tests).
    """
    return simulate_branching_neural_tpp_mixture_csep(
        models,
        seq,
        t_start=t_start,
        t_end=t_end,
        n_sims=n_sims,
        grid_sizes=(12, 30),
        compute_space_mag_L=True,
        seed=seed,
        max_events_per_sim=2500,
    )


def _benchmark_branching_cpu_latency(model: BranchingSpatialNeuralTPP, seqs_by_id: dict[str, dict]) -> dict:
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    m_cpu = BranchingSpatialNeuralTPP(in_dim=model.in_dim, hidden_dim=model.hidden_dim, n_time_mix=model.n_time_mix, dropout=0.0).to("cpu").float().eval()
    m_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    targets = [
        ("SoCal_6h", "SoCal_02_19920423_M6.1", 0.25),
        ("SoCal_24h", "SoCal_02_19920423_M6.1", 1.0),
        ("Kaikoura_24h", "NZ_GeoNet_18_20161113_M7.8", 1.0),
    ]
    res = {}
    with torch.no_grad():
        for lbl, sid, t_ctx in targets:
            if sid not in seqs_by_id:
                continue
            s = seqs_by_id[sid]
            for _ in range(5):
                c = build_causal_event_tensors(s, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
                h0 = torch.tanh(m_cpu.init_h_net(c["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
                hs, _ = m_cpu.gru(m_cpu.in_norm(c["feats"]).unsqueeze(0), h0)
                _ = m_cpu.decode_time_params(hs[:, -1, :])
                _ = m_cpu.decode_parent_params(hs[0])
                _ = m_cpu.decode_branch_space_params(hs[:, -1, :])
                _ = m_cpu.decode_mag_params(hs[:, -1, :])
            ts = []
            for _ in range(40):
                t0 = time.perf_counter()
                c = build_causal_event_tensors(s, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
                h0 = torch.tanh(m_cpu.init_h_net(c["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
                hs, _ = m_cpu.gru(m_cpu.in_norm(c["feats"]).unsqueeze(0), h0)
                _ = m_cpu.decode_time_params(hs[:, -1, :])
                _ = m_cpu.decode_parent_params(hs[0])
                _ = m_cpu.decode_branch_space_params(hs[:, -1, :])
                _ = m_cpu.decode_mag_params(hs[:, -1, :])
                ts.append((time.perf_counter() - t0) * 1000.0)
            res[lbl] = {"median_ms": round(float(np.median(ts)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3), "n_ctx": int(len(c["feats"]))}
    torch.set_num_threads(prev_thr)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/branching_ntpp_csep.json")
    ap.add_argument("--reuse-hp-from", type=str, default="")
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    reused_hp = json.loads(Path(args.reuse_hp_from).read_text())["hp_by_region"] if args.reuse_hp_from else {}

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    seqs = load_all_sequences(Path(args.data_dir))
    seqs_by_id = {s["seq_id"]: s for s in seqs}
    all_regions = sorted(list({s["region"] for s in seqs}))
    my_regions = all_regions[args.rank::args.world_size]
    seeds = [101] if args.smoke else SEEDS_5
    n_sims = 20 if args.smoke else args.n_sims
    op_cutoffs = [("1h", 1.0 / 24.0), ("6h", 6.0 / 24.0)] if args.smoke else OP_CURVE_T_CTX

    if args.smoke:
        my_regions = ["SoCal"]

    probe = BranchingSpatialNeuralTPP()
    n_params = probe.count_parameters()
    print(f"[BranchingNeuralTPP rank={args.rank}/{args.world_size} dev={device}] params={n_params}, regions={my_regions}", flush=True)

    hp_by_region = {}
    records_per_seed = {str(sd): {h: [] for h in HORIZONS} for sd in seeds}
    op_per_seed = {str(sd): {lbl: [] for lbl, _ in op_cutoffs} for sd in seeds}
    csep_by_h = {h: [] for h in HORIZONS}
    latency = None

    for r_test in my_regions:
        tr_seqs = [s for s in seqs if s["region"] != r_test]
        te_seqs = [s for s in seqs if s["region"] == r_test]
        if args.smoke:
            tr_seqs = tr_seqs[:16]
            te_seqs = te_seqs[:2]
        ex_tr = []
        for s in tr_seqs:
            c_max = {}
            for (t_ctx_w, t_end_w) in TRAIN_WINDOWS:
                if t_end_w not in c_max:
                    c_max[t_end_w] = build_causal_event_tensors(s, t_end_w, device=device, dtype=dtype)
                n_t = int(np.sum((s["t_days_np"] >= t_ctx_w) & (s["t_days_np"] < t_end_w)))
                ex_tr.append({
                    "seq": s, "seq_id": s["seq_id"], "region": s["region"],
                    "t_ctx": t_ctx_w, "t_end": t_end_w, "n_tgt_pre": n_t,
                    "cache": c_max[t_end_w],
                })
        t_hp = time.time()
        if args.smoke:
            wd, ep, sc = 1e-3, 2, 0.0
            hp_by_region[r_test] = {"wd": wd, "epochs": ep, "inner_val_ll": round(sc, 5), "hp_sec": round(time.time() - t_hp, 1)}
        elif r_test in reused_hp:
            hp_by_region[r_test] = dict(reused_hp[r_test])
            wd, ep, sc = float(reused_hp[r_test]["wd"]), int(reused_hp[r_test]["epochs"]), float(reused_hp[r_test]["inner_val_ll"])
        else:
            wd, ep, sc = select_neural_tpp_hp_inner_loro(ex_tr, device=device, dtype=dtype, model_cls=BranchingSpatialNeuralTPP)
            hp_by_region[r_test] = {"wd": wd, "epochs": ep, "inner_val_ll": round(sc, 5), "hp_sec": round(time.time() - t_hp, 1)}
        print(f"  [{r_test}] inner-LORO selected wd={wd}, epochs={ep} (val={sc:.4f}, {time.time()-t_hp:.1f}s)", flush=True)

        trained_models = []
        for sd in seeds:
            mdl, _, _ = fit_neural_tpp_single(
                ex_tr, None, wd=wd, n_epochs=ep, seed=sd, device=device, dtype=dtype,
                early_stop=False, model_cls=BranchingSpatialNeuralTPP,
            )
            trained_models.append(mdl)
            for h_name, (t_ctx, t_end) in HORIZONS.items():
                records_per_seed[str(sd)][h_name].extend(_eval_model_on_seqs(mdl, te_seqs, t_ctx, t_end, device, dtype))
            for lbl, t_ctx in op_cutoffs:
                op_per_seed[str(sd)][lbl].extend(_eval_model_on_seqs(mdl, te_seqs, t_ctx, t_ctx + 3.0, device, dtype))

        if r_test == "SoCal" and latency is None:
            latency = _benchmark_branching_cpu_latency(trained_models[0], seqs_by_id)

        # True 5-seed mixture CSEP on held-out region sequences
        for h_name, (t_ctx, t_end) in HORIZONS.items():
            for si, s in enumerate(te_seqs):
                out = _simulate_5seed_mixture_csep(trained_models, s, t_ctx, t_end, n_sims=n_sims, seed=100 + si)
                out["horizon"] = h_name
                out["arm"] = "NeuralTPP_Branching"
                out["seq_id"] = s["seq_id"]
                out["region"] = s["region"]
                csep_by_h[h_name].append(out)
        print(f"  [{r_test}] 5 seeds + 1,000-sim 12x12/30x30 CSEP complete ({time.time()-t0:.1f}s elapsed)", flush=True)

    payload = {
        "meta": {
            "label": "POST-HOC",
            "model": "BranchingSpatialNeuralTPP",
            "n_params": n_params,
            "seeds": seeds,
            "regions": my_regions,
            "n_sims": n_sims,
            "rank": args.rank,
            "world_size": args.world_size,
            "smoke": bool(args.smoke),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "hp_by_region": hp_by_region,
        "records_per_seed": records_per_seed,
        "op_curve_per_seed": op_per_seed,
        "csep_results": csep_by_h,
        "latency_cpu_1thread": latency,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"Saved {args.out} ({time.time()-t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
