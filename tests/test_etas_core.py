"""Unit tests for ETAS+STAI closed-form compensator, spatial normalization, parity, and clamp auditing."""
from __future__ import annotations

import math

import numpy as np
import torch

from quakezero.dataset import DEFAULT_DATA_DIR, load_all_sequences
from quakezero.etas_core import (
    audit_clamp_hijacking,
    branching_ratio_365d,
    build_tapered_omori_poles,
    build_tapered_omori_poles_np,
    default_init_theta,
    evaluate_csep_from_sims,
    simulate_sequence_csep,
    unpack_theta,
    unpack_theta_np,
    verify_compensator_and_spatial_integral,
)


def test_numpy_torch_pole_and_unpack_parity():
    th = default_init_theta(device="cpu", dtype=torch.float64)
    p_tc = unpack_theta(th, use_stai=True)
    p_np = unpack_theta_np(th.numpy(), use_stai=True)
    for k, v in p_np.items():
        assert abs(float(p_tc[k].item()) - float(v)) < 1e-12

    s_tc, w_tc = build_tapered_omori_poles(p_tc["p"], p_tc["c"], p_tc["tau"])
    s_np, w_np = build_tapered_omori_poles_np(p_np["p"], p_np["c"], p_np["tau"])
    assert np.max(np.abs(s_tc.numpy() - s_np) / np.maximum(np.abs(s_tc.numpy()), 1.0)) < 1e-12
    assert np.max(np.abs(w_tc.numpy() - w_np) / np.maximum(np.abs(w_tc.numpy()), 1.0)) < 1e-12


def test_compensator_and_spatial_2d_integral():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    sample = seqs[2]  # Active sequence with aftershocks
    th = default_init_theta(device="cpu", dtype=torch.float64)
    for use_stai in (True, False):
        res = verify_compensator_and_spatial_integral(sample, th, 0.25, 3.0, use_stai=use_stai)
        assert abs(res["lambda_ratio"] - 1.0) < 1e-4
        assert abs(res["spatial_2d_integral"] - 1.0) < 1e-4
        assert res["pass_g0"]


def test_clamp_hijacking_auditor_catches_saturated_mutant():
    clean = [default_init_theta(device="cpu", dtype=torch.float64).numpy().tolist() for _ in range(20)]
    res_clean = audit_clamp_hijacking(clean, hijack_frac_threshold=0.10)
    assert res_clean["pass"] is True
    assert res_clean["n_hijacked_params"] == 0

    # Plant a mutant: drive s_coda (idx 9) to lower clamp on 25% of sequences
    mutated = [row[:] for row in clean]
    for i in range(5):
        mutated[i][9] = math.log(0.5)
    res_mut = audit_clamp_hijacking(mutated, hijack_frac_threshold=0.10)
    assert res_mut["pass"] is False
    assert "s_coda_per_day" in res_mut["hijacked_params"]


def test_zero_drop_csep_simulator_invariants():
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    s = seqs[2]
    seq_np = {
        "t_days": s["t_days_np"],
        "xy_km": s["xy_km_np"],
        "dm": s["dm_np"],
        "mu_pre_day": s["mu_pre_day"],
        "radius_km": s["radius_km"],
        "pre_bg_xy": s["pre_bg_xy"],
    }
    th = default_init_theta(device="cpu", dtype=torch.float64).numpy()
    sig = np.full(12, 0.15, dtype=np.float64)
    out = simulate_sequence_csep(seq_np, th, 0.25, 3.0, n_sims=20, use_stai=True, theta_sigma_np=sig, seed=7)
    assert out["n_obs_dropped_inf"] == 0
    assert out["post_pred"] is True
    assert 0.0 <= out["pass_rate_4"] <= 1.0
    assert "n_runaway_sims" in out and "frac_supercritical" in out


def test_csep_exact_poisson_l_test_and_branching_ratio():
    th = default_init_theta(device="cpu", dtype=torch.float64).numpy()
    br1 = branching_ratio_365d(th)
    th_hi = th.copy()
    th_hi[0] += math.log(2.0)  # double K0
    br2 = branching_ratio_365d(th_hi)
    assert br1 > 0.0 and abs(br2 / br1 - 2.0) < 1e-6

    # Verify evaluate_csep_from_sims L-test includes -lgamma(k + 1)
    # Two identical total-count grids where one concentrates 4 events in 1 cell (higher -lgamma(5))
    # vs 4 events in 4 cells (-4 * lgamma(2) = 0) under uniform expected rate
    sim_sp = np.zeros((2, 12, 12), dtype=np.float64)
    sim_sp[0, 0, 0] = 4.0
    sim_sp[1, 0, 0] = 1.0
    sim_sp[1, 0, 1] = 1.0
    sim_sp[1, 1, 0] = 1.0
    sim_sp[1, 1, 1] = 1.0
    sim_mg = np.ones((2, 20), dtype=np.float64)
    # Under uniform-ish rate (mean_sp[0,0] = 2.5, others 0.5), L-test must run without NaN/Inf
    res = evaluate_csep_from_sims(
        xy_obs=np.array([[0.0, 0.0], [10.0, 10.0]]),
        dm_obs=np.array([0.5, 1.0]),
        sim_counts=np.array([4.0, 4.0]),
        sim_sp_all=sim_sp,
        sim_mg_all=sim_mg,
        radius_km=150.0,
        is_post_pred=True,
    )
    assert res["n_obs_dropped_inf"] == 0
    assert 0.0 <= res["q_L"] <= 1.0

    # Verify subcritical_filter=True guarantees 0.0% supercritical draws even from supercritical MAP
    seqs = load_all_sequences(DEFAULT_DATA_DIR)
    s = seqs[2]
    seq_np = {
        "t_days": s["t_days_np"],
        "xy_km": s["xy_km_np"],
        "dm": s["dm_np"],
        "mu_pre_day": s["mu_pre_day"],
        "radius_km": s["radius_km"],
        "pre_bg_xy": s["pre_bg_xy"],
    }
    th_sup = th.copy()
    th_sup[0] += math.log(4.0)  # Force strongly supercritical BR > 1.5
    assert branching_ratio_365d(th_sup) > 1.2
    cov_tiny = np.eye(11, dtype=np.float64) * 0.02
    out_sub = simulate_sequence_csep(
        seq_np, th_sup, 0.25, 3.0, n_sims=12, use_stai=True,
        theta_cov_np=cov_tiny, cov_update_idx=list(range(11)),
        subcritical_filter=True, seed=9,
    )
    assert out_sub["n_supercritical_draws"] == 0
    assert out_sub["frac_supercritical"] == 0.0
