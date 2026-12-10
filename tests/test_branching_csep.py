"""Unit tests for region-level permutation tests, covariance capping, multi-grid CSEP, and BranchingSpatialNeuralTPP invariants."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch

from quakezero.baselines import cap_covariance_marginal_sd
from quakezero.dataset import load_all_sequences
from quakezero.etas_core import evaluate_csep_from_sims, simulate_sequence_csep
from quakezero.neural_tpp import (
    BranchingSpatialNeuralTPP,
    _rollout_branching_neural_tpp_batch,
    build_causal_event_tensors,
    simulate_branching_neural_tpp_csep,
    simulate_branching_neural_tpp_mixture_csep,
)
from quakezero.stats import sequence_cluster_bootstrap

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_exact_region_sign_flip_and_sign_test():
    # 8 regions, all +1 -> exact one-sided p = 1/256 = 0.00390625
    cand, base = [], []
    for r_idx in range(8):
        reg = f"R{r_idx}"
        for s_idx in range(4):
            sid = f"{reg}_{s_idx}"
            cand.append({"seq_id": sid, "region": reg, "n_tgt": 10, "ll_total": -30.0, "ll_time": -10.0, "ll_space": -15.0, "ll_mag": -5.0})
            base.append({"seq_id": sid, "region": reg, "n_tgt": 10, "ll_total": -32.0, "ll_time": -10.0, "ll_space": -17.0, "ll_mag": -5.0})
    out = sequence_cluster_bootstrap(cand, base, n_boot=200, seed=1)
    assert abs(out["region_sign_flip_p"] - (1.0 / 256.0)) < 1e-12
    assert abs(out["region_sign_test_p"] - (1.0 / 256.0)) < 1e-12


def test_cap_covariance_marginal_sd_preserves_psd_and_correlations():
    rng = np.random.default_rng(7)
    A = rng.standard_normal((11, 11))
    cov = torch.tensor(A @ A.T + np.diag(np.linspace(0.1, 5.0, 11)), dtype=torch.float64)
    capped = cap_covariance_marginal_sd(cov, max_sd=0.66)
    sds = torch.sqrt(torch.diag(capped))
    assert float(sds.max().item()) <= 0.66 + 1e-12
    evals = torch.linalg.eigvalsh(capped)
    assert float(evals.min().item()) > 0.0
    # Correlation matrix unchanged
    corr_orig = cov / torch.outer(torch.sqrt(torch.diag(cov)), torch.sqrt(torch.diag(cov)))
    corr_cap = capped / torch.outer(sds, sds)
    assert torch.allclose(corr_orig, corr_cap, atol=1e-10)


def test_csep_multigrid_and_space_mag_l_test():
    seqs = load_all_sequences(DATA_DIR)
    s = seqs[0]
    seq_np = {
        "seq_id": s["seq_id"], "region": s["region"], "radius_km": float(s["radius_km"]),
        "mu_pre_day": float(s["mu_pre_day"]), "t_days": s["t_days_np"],
        "xy_km": s["xy_km_np"], "dm": s["dm_np"], "pre_bg_xy": s["pre_bg_xy"],
    }
    th = np.array([-3.0, 1.2, 0.0, -3.5, 1.0, 0.5, 0.4, 0.0, 0.0, -2.0, 0.0, 0.8], dtype=np.float64)
    out = simulate_sequence_csep(
        seq_np, th, t_start=0.25, t_end=3.0, n_sims=30,
        grid_sizes=(12, 30), compute_space_mag_L=True, seed=11,
    )
    assert out["n_obs_dropped_inf"] == 0
    assert "all4_pass" in out and "L_sm_pass" in out and "all4_sm_pass" in out
    assert "grid_30" in out and out["grid_30"]["n_grid"] == 30
    assert "L_sm_pass" in out["grid_30"]
    assert "br_p50" in out and "frac_br_ge_2" in out


def test_branching_neural_tpp_strict_causality_and_csep():
    seqs = load_all_sequences(DATA_DIR)
    s = seqs[0]
    torch.manual_seed(123)
    model = BranchingSpatialNeuralTPP(hidden_dim=64, n_time_mix=16, dropout=0.0).double().eval()
    # Parameter count stays comparable to QuakeZero (~25.5k) and 3-anchor TPP (~26.7k)
    assert 20000 <= model.count_parameters() <= 35000

    # Strict causality: mutating events with t >= 3.0 must NOT alter H1 [0.25, 3.0) LL
    s_mut = copy.deepcopy(s)
    future_mask = s_mut["t_days_np"] >= 3.0
    if np.any(future_mask):
        s_mut["xy_km_np"][future_mask] += 25.0
        s_mut["dm_np"][future_mask] += 1.0
    with torch.no_grad():
        r1 = model.eval_sequence_ll(s, 0.25, 3.0)
        r2 = model.eval_sequence_ll(s_mut, 0.25, 3.0)
    assert abs(float(r1["ll_total"].item()) - float(r2["ll_total"].item())) < 1e-10

    # Zero-drop multi-grid CSEP works cleanly and preserves exact simulator invariants
    c_out = simulate_branching_neural_tpp_csep(
        model, s, t_start=0.25, t_end=3.0, n_sims=20, grid_sizes=(12, 30), compute_space_mag_L=True, seed=5
    )
    assert c_out["n_obs_dropped_inf"] == 0
    assert "grid_30" in c_out and "all4_sm_pass" in c_out


def test_branching_csep_bg_floor_untruncated_parents_and_cap():
    """Verify 0.7 KDE + 0.3 Uniform bg floor, untruncated parents (>512), 2500 cap, and 5-seed mixture."""
    import importlib.util
    import inspect

    sig = inspect.signature(simulate_branching_neural_tpp_csep)
    assert sig.parameters["max_events_per_sim"].default == 2500
    sig_mix = inspect.signature(simulate_branching_neural_tpp_mixture_csep)
    assert sig_mix.parameters["max_events_per_sim"].default == 2500

    # 1. Verify untruncated parent bank on largest sequence (Kaikoura 24h has n_pre = 699 > 512)
    seqs = load_all_sequences(DATA_DIR)
    kai = [s for s in seqs if s["seq_id"] == "NZ_GeoNet_18_20161113_M7.8"][0]
    cache = build_causal_event_tensors(kai, 1.0, device=torch.device("cpu"), dtype=torch.float32)
    assert cache["n_events"] > 512
    torch.manual_seed(7)
    model = BranchingSpatialNeuralTPP(hidden_dim=64, n_time_mix=16, dropout=0.0).float().eval()
    raw_kai = _rollout_branching_neural_tpp_batch(
        model, kai, t_start=1.0, t_end=7.0, n_sims=4, grid_sizes=(12, 30), compute_space_mag_L=True, seed=9,
        max_events_per_sim=20,
    )
    assert raw_kai["n_pre_init"] == cache["n_events"] > 512
    assert raw_kai["parent_bank_capacity"] >= cache["n_events"] + 20

    # 2. Directly prove BOTH parents at index >= 512 AND parents at index < 512 actively trigger offspring!
    # Build a synthetic 600-parent pre-cutoff catalog: indices 0..511 at (-100, 0) and indices 512..599 at (+100, 0).
    def _make_600_parent_seq(hi_mag_late: bool) -> dict:
        s_syn = copy.deepcopy(seqs[0])
        n_early, n_late = 512, 88
        n_tot = n_early + n_late
        t_pre = np.linspace(-10.0, 0.24, n_tot)
        xy_pre = np.zeros((n_tot, 2), dtype=np.float64)
        xy_pre[:n_early, 0] = -100.0
        xy_pre[n_early:, 0] = 100.0
        dm_pre = np.zeros(n_tot, dtype=np.float64)
        if hi_mag_late:
            dm_pre[n_early:] = 4.5  # ONLY indices >= 512 have huge magnitude
        else:
            dm_pre[:n_early] = 4.5  # ONLY indices < 512 have huge magnitude
        s_syn["t_days_np"] = np.concatenate([t_pre, np.array([0.30])])
        s_syn["xy_km_np"] = np.vstack([xy_pre, np.array([[0.0, 0.0]])])
        s_syn["dm_np"] = np.concatenate([dm_pre, np.array([0.5])])
        s_syn["p_bg_np"] = np.full(n_tot + 1, 1e-5, dtype=np.float64)
        s_syn["pre_bg_xy"] = np.array([[0.0, 0.0]], dtype=np.float64)
        return s_syn

    m_trig = BranchingSpatialNeuralTPP(hidden_dim=64, n_time_mix=16, dropout=0.0).float().eval()
    with torch.no_grad():
        # Force pure triggering (w_bg -> 0.005), strong alpha_sp (~4.0), weak temporal decay (p_sp ~ 0.4), tight spatial kernel
        m_trig.parent_head[-1].weight.zero_()
        m_trig.parent_head[-1].bias.copy_(torch.tensor([0.0, math.log(0.1)]))  # u_p = 0, d0 = 0.1 km^2
        m_trig.branch_space_head[-1].weight.zero_()
        m_trig.branch_space_head[-1].bias.copy_(torch.tensor([-10.0, 8.0, -8.0, 0.0, -10.0, 4.0]))
        m_trig.time_head[-1].weight.zero_()
        m_trig.time_head[-1].bias.zero_()
        m_trig.time_head[-1].bias[m_trig.n_time_mix:2 * m_trig.n_time_mix] = -4.0  # quick events inside [0.25, 0.35)

    # Case A: high-mag parents at indices 512..599 (+100, 0) -> majority of simulated events must land on x > 0 (cols 6..11)
    raw_late = _rollout_branching_neural_tpp_batch(
        m_trig, _make_600_parent_seq(hi_mag_late=True), t_start=0.25, t_end=0.35, n_sims=40,
        grid_sizes=(12,), compute_space_mag_L=False, seed=17, max_events_per_sim=3,
    )
    assert raw_late["n_pre_init"] == 600
    sp_late = raw_late["sim_sp_by_g"][12].sum(axis=0)  # (12, 12), axis 0 is x
    assert sp_late[6:, :].sum() > 0.85 * sp_late.sum()

    # Case B: high-mag parents at indices 0..511 (-100, 0) -> majority of simulated events must land on x < 0 (cols 0..5)
    raw_early = _rollout_branching_neural_tpp_batch(
        m_trig, _make_600_parent_seq(hi_mag_late=False), t_start=0.25, t_end=0.35, n_sims=40,
        grid_sizes=(12,), compute_space_mag_L=False, seed=17, max_events_per_sim=3,
    )
    assert raw_early["n_pre_init"] == 600
    sp_early = raw_early["sim_sp_by_g"][12].sum(axis=0)
    assert sp_early[:6, :].sum() > 0.85 * sp_early.sum()

    # 3. Direct unit test of scripts/run_branching_ntpp.py::_simulate_5seed_mixture_csep (exact paper simulator)
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_branching_ntpp.py"
    spec = importlib.util.spec_from_file_location("run_branching_ntpp", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    models_5 = [BranchingSpatialNeuralTPP(hidden_dim=64, n_time_mix=16, dropout=0.0).float().eval() for _ in range(5)]
    c_mix = mod._simulate_5seed_mixture_csep(models_5, kai, t_start=1.0, t_end=7.0, n_sims=10, seed=9)
    assert c_mix["n_obs_dropped_inf"] == 0
    assert "grid_30" in c_mix and "all4_sm_pass" in c_mix and "all4_sm_pass" in c_mix["grid_30"]

    # 4. Verify 30% uniform background floor: force w_bg ~ 1, put 1 bg point at (0, 0), and a 70/30 test catalog
    # (7 events near (0,0) + 3 events at r=110 km). With 0.7 KDE + 0.3 Uniform, S-test passes; without the 30% floor,
    # 15 km KDE puts <1e-11 mass at 110 km and S-test fails with q_S ~ 0.
    s_bg = copy.deepcopy(seqs[0])
    s_bg["pre_bg_xy"] = np.array([[0.0, 0.0]], dtype=np.float64)
    keep_m = ~((s_bg["t_days_np"] >= 0.25) & (s_bg["t_days_np"] < 0.35))
    obs_xy = np.array([
        [0.0, 0.0], [5.0, -5.0], [-5.0, 5.0], [8.0, 2.0], [-6.0, -4.0], [3.0, 7.0], [-2.0, -8.0],
        [110.0, 0.0], [-110.0, 0.0], [0.0, 110.0],
    ], dtype=np.float64)
    obs_t = np.linspace(0.26, 0.34, len(obs_xy))
    obs_dm = np.full(len(obs_xy), 0.5, dtype=np.float64)
    obs_pbg = np.full(len(obs_xy), 1e-5, dtype=np.float64)
    s_bg["t_days_np"] = np.concatenate([s_bg["t_days_np"][keep_m], obs_t])
    s_bg["xy_km_np"] = np.vstack([s_bg["xy_km_np"][keep_m], obs_xy])
    s_bg["dm_np"] = np.concatenate([s_bg["dm_np"][keep_m], obs_dm])
    s_bg["p_bg_np"] = np.concatenate([s_bg["p_bg_np"][keep_m], obs_pbg])
    with torch.no_grad():
        model.branch_space_head[-1].weight.zero_()
        model.branch_space_head[-1].bias.zero_()
        model.branch_space_head[-1].bias[0] = 12.0  # w_bg -> 0.995
        model.time_head[-1].weight.zero_()
        model.time_head[-1].bias.zero_()
        model.time_head[-1].bias[model.n_time_mix:2 * model.n_time_mix] = -5.0  # short inter-event times
    c_bg = simulate_branching_neural_tpp_csep(
        model, s_bg, t_start=0.25, t_end=0.35, n_sims=200, grid_sizes=(12,), compute_space_mag_L=False, seed=13,
        max_events_per_sim=20,
    )
    assert c_bg["exp_N"] > 1.0
    assert c_bg["S_pass"] is True and c_bg["q_S"] > 0.05
    assert c_bg["n_obs_dropped_inf"] == 0
