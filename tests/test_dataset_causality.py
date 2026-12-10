"""Strict causality and zero-overlap dataset integrity tests."""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import torch

from quakezero.dataset import DEFAULT_DATA_DIR, load_all_sequences
from quakezero.etas_core import default_init_theta
from quakezero.model import compute_causal_ctx_bundle


def test_strict_causality_future_mutation_invariance():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    seq_orig = seqs[2]
    t_ctx = 0.25
    th = default_init_theta(device="cpu", dtype=torch.float64)

    # Create a mutated copy where ALL events with t >= t_ctx are violently corrupted
    seq_mut = copy.deepcopy(seq_orig)
    future_mask = seq_mut["t_days_np"] >= t_ctx
    assert int(np.sum(future_mask)) > 0
    seq_mut["xy_km_np"][future_mask] += 75.0
    seq_mut["dm_np"][future_mask] += 3.5
    seq_mut["xy_km"] = torch.tensor(seq_mut["xy_km_np"], dtype=torch.float64)
    seq_mut["dm"] = torch.tensor(seq_mut["dm_np"], dtype=torch.float64)
    # Clear any cached device tensors
    for k in [k for k in list(seq_mut.keys()) if k.startswith("_dev_")]:
        del seq_mut[k]

    b_orig = compute_causal_ctx_bundle(seq_orig, th, t_ctx)
    b_mut = compute_causal_ctx_bundle(seq_mut, th, t_ctx)

    max_diff = float(np.max(np.abs(b_orig["feat"] - b_mut["feat"])))
    assert max_diff == 0.0, f"Future events leaked into causal features! max_diff={max_diff}"
    assert b_orig["n_ctx"] == b_mut["n_ctx"]
    assert abs(b_orig["lam_ctx"] - b_mut["lam_ctx"]) < 1e-12


def test_zero_spatiotemporal_overlaps_across_8_regions():
    manifest = json.loads((DEFAULT_DATA_DIR / "manifest.json").read_text())
    m_seqs = manifest["sequences"]
    assert len(m_seqs) == 249
    regions = {r["region"] for r in m_seqs}
    assert len(regions) == 8

    n_overlap = 0
    for i in range(len(m_seqs)):
        for j in range(i + 1, len(m_seqs)):
            dt_d = abs(m_seqs[i]["main_t_sec"] - m_seqs[j]["main_t_sec"]) / 86400.0
            if dt_d <= 30.0:
                lat1, lon1 = math.radians(m_seqs[i]["main_lat"]), math.radians(m_seqs[i]["main_lon"])
                lat2, lon2 = math.radians(m_seqs[j]["main_lat"]), math.radians(m_seqs[j]["main_lon"])
                a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
                dist = 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))
                if dist <= 200.0:
                    n_overlap += 1
    assert n_overlap == 0
