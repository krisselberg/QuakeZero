"""Unit tests for NeuralSTPP_RECAST normalization, causality, capacity parity, and CSEP."""
from __future__ import annotations

import copy

import numpy as np
import torch

from quakezero.dataset import DEFAULT_DATA_DIR, load_all_sequences
from quakezero.model import count_quakezero_params
from quakezero.neural_tpp import (
    NeuralSTPP_RECAST,
    build_causal_event_tensors,
    simulate_neural_tpp_csep,
    verify_neural_tpp_integrals,
)


def test_neural_tpp_integrals_and_parameter_matching():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    model = NeuralSTPP_RECAST(hidden_dim=64, n_time_mix=16, dropout=0.0).double().eval()
    n_tpp = model.count_parameters()
    n_qz = count_quakezero_params(in_dim=73, n_members=3)
    # Parameter-matched or slightly larger capacity than QuakeZero so baseline is never starved
    assert n_tpp >= n_qz, f"Expected NeuralTPP ({n_tpp}) >= QuakeZero ({n_qz})"

    chk = verify_neural_tpp_integrals(model, seqs[2], 0.25, 3.0)
    assert chk["pass"], f"Neural TPP integral check failed: {chk}"


def test_neural_tpp_strict_causality():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    s0 = seqs[2]
    s1 = copy.deepcopy(s0)
    t_ctx = 0.25
    fut = s1["t_days_np"] >= t_ctx
    s1["xy_km_np"][fut] += 50.0
    s1["dm_np"][fut] += 2.0

    c0 = build_causal_event_tensors(s0, t_ctx, device=torch.device("cpu"), dtype=torch.float64)
    c1 = build_causal_event_tensors(s1, t_ctx, device=torch.device("cpu"), dtype=torch.float64)
    assert c0["n_events"] == c1["n_events"]
    assert float(torch.max(torch.abs(c0["feats"] - c1["feats"])).item()) == 0.0


def test_neural_tpp_csep_zero_drop():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    model = NeuralSTPP_RECAST(hidden_dim=64, n_time_mix=16, dropout=0.0).float().eval()
    out = simulate_neural_tpp_csep(model, seqs[2], 0.25, 3.0, n_sims=32, seed=42)
    assert out["n_obs_dropped_inf"] == 0
    assert 0.0 <= out["pass_rate_4"] <= 1.0
    assert np.isfinite(out["exp_N"])


def test_neural_tpp_zero_target_truncation_on_largest_sequence():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    biggest = max(seqs, key=lambda s: int(np.sum((s["t_days_np"] >= 1.0) & (s["t_days_np"] < 7.0))))
    expected_n = int(np.sum((biggest["t_days_np"] >= 1.0) & (biggest["t_days_np"] < 7.0)))
    assert expected_n > 1500
    model = NeuralSTPP_RECAST(hidden_dim=64, n_time_mix=16, dropout=0.0).float().eval()
    r = model.eval_sequence_ll(biggest, 1.0, 7.0)
    assert r["n_tgt"] == expected_n, f"Target truncation detected: {r['n_tgt']} != {expected_n}"
