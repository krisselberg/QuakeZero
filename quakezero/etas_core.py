"""Closed-Form Parametric ETAS + Closed-Loop STAI Core Engine for QuakeZero.

Provides:
  1. 32-pole tapered Omori-Utsu temporal kernel (PyTorch + pure-NumPy parity to < 1e-12).
  2. Closed-form temporal compensator (under piecewise-exponential inter-event STAI decay)
     and 2D spatial log-likelihood.
  3. Optional anisotropic bilateral tip spatial modulator (ablation arm).
  4. Numerical quadrature verifier for compensator and 2D spatial normalization.
  5. Parameter clamp-saturation auditor.
  6. Posterior-predictive zero-drop closed-loop STAI CSEP simulator (N, S, M, L tests).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch


def _log_factorial_arr(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    out = np.fromiter((math.lgamma(v + 1.0) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(arr.shape)


def build_tapered_omori_poles(
    p: torch.Tensor,
    c: torch.Tensor,
    tau: torch.Tensor,
    K: int = 32,
    dt_max: float = 200.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    u_max = torch.log(14.0 / torch.clamp(c, min=1e-5))
    t_eff = torch.minimum(torch.tensor(dt_max, dtype=p.dtype, device=p.device), 8.0 * tau)
    u_min = torch.log(2e-4 / (t_eff + c)) / torch.clamp(p, min=0.5)
    grid = torch.linspace(0.0, 1.0, K, dtype=p.dtype, device=p.device)
    u = u_min + grid * (u_max - u_min)
    du = (u_max - u_min) / (K - 1)
    s_raw = torch.exp(u)
    s = s_raw + 1.0 / tau
    trap = torch.ones(K, dtype=p.dtype, device=p.device)
    trap[0] = 0.5
    trap[-1] = 0.5
    lg_p = torch.lgamma(p)
    log_w = torch.log(trap * du) - lg_p + p * u - c * s_raw
    w = torch.exp(torch.clamp(log_w, min=-40.0, max=40.0))
    return s, w


def build_tapered_omori_poles_np(
    p: float,
    c: float,
    tau: float = 365.0,
    K: int = 32,
    dt_max: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    u_max = math.log(14.0 / max(c, 1e-5))
    t_eff = min(dt_max, 8.0 * tau)
    u_min = math.log(2e-4 / (t_eff + c)) / max(p, 0.5)
    grid = np.linspace(0.0, 1.0, K, dtype=np.float64)
    u = u_min + grid * (u_max - u_min)
    du = (u_max - u_min) / (K - 1)
    s_raw = np.exp(u)
    s = s_raw + 1.0 / tau
    trap = np.ones(K, dtype=np.float64)
    trap[0] = 0.5
    trap[-1] = 0.5
    lg_p = math.lgamma(p)
    log_w = np.log(trap * du) - lg_p + p * u - c * s_raw
    w = np.exp(np.clip(log_w, -40.0, 40.0))
    return s, w


def exact_exp_integral(s: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    x = s * dt
    return torch.where(
        x > 1e-4,
        (1.0 - torch.exp(-x)) / torch.clamp(s, min=1e-30),
        dt * (1.0 - 0.5 * x + (1.0 / 6.0) * x * x - (1.0 / 24.0) * x * x * x),
    )


_PSI_GRID_CACHE: dict = {}
_LOG_DT_MIN = math.log(1e-9)
_LOG_DT_MAX = math.log(300.0)
_N_PSI_GRID = 4096


def _get_dt_psi_grid(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    if key not in _PSI_GRID_CACHE:
        lg = torch.linspace(_LOG_DT_MIN, _LOG_DT_MAX, _N_PSI_GRID, dtype=dtype, device=device)
        _PSI_GRID_CACHE[key] = torch.exp(lg)
    return _PSI_GRID_CACHE[key]


def build_log_psi_grid(s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    dt_g = _get_dt_psi_grid(s.device, s.dtype)
    psi_g = torch.sum(torch.exp(-dt_g[:, None] * s[None, :]) * w[None, :], dim=1)
    return torch.log(torch.clamp(psi_g, min=1e-38))


def lookup_psi(dt_mat: torch.Tensor, log_psi_grid: torch.Tensor) -> torch.Tensor:
    dt_cl = torch.clamp(dt_mat, min=1e-9, max=300.0)
    pos = (torch.log(dt_cl) - _LOG_DT_MIN) * ((_N_PSI_GRID - 1) / (_LOG_DT_MAX - _LOG_DT_MIN))
    pos = torch.clamp(pos, 0.0, float(_N_PSI_GRID - 1) - 1e-4)
    i0 = pos.long()
    frac = pos - i0.to(pos.dtype)
    lp = log_psi_grid[i0] * (1.0 - frac) + log_psi_grid[i0 + 1] * frac
    return torch.exp(lp)


PARAM_NAMES = [
    "log_k0", "raw_alpha", "raw_p", "log_c",
    "log_d0", "raw_gamma_sp", "raw_rho", "log_mu_scale",
    "raw_eta0", "log_s_coda", "raw_gam_stai", "log_beta",
]

PHYS_NAMES = [
    "k0", "alpha", "p", "c_days",
    "d0_km2", "gamma_sp", "rho", "mu_scale",
    "eta_max", "s_coda_per_day", "gamma_stai", "beta",
]


def default_init_theta(device="cpu", dtype=torch.float64) -> torch.Tensor:
    return torch.tensor([
        math.log(0.03),
        0.0,
        -0.5,
        math.log(0.005),
        math.log(0.5),
        0.0,
        -0.7,
        0.0,
        -1.5,
        math.log(12.0),
        0.0,
        math.log(2.3026),
    ], device=device, dtype=dtype)


def unpack_theta(theta: torch.Tensor, use_stai: bool = True) -> dict:
    k0 = torch.exp(torch.clamp(theta[0], -10.0, 2.5))
    alpha = 0.2 + 3.0 * torch.sigmoid(theta[1])
    p = 0.65 + 1.15 * torch.sigmoid(theta[2])
    c = torch.exp(torch.clamp(theta[3], math.log(1e-5), math.log(0.5)))
    tau = torch.tensor(365.0, dtype=theta.dtype, device=theta.device)
    d0 = torch.exp(torch.clamp(theta[4], math.log(0.005), math.log(100.0)))
    gamma_sp = 2.0 * torch.sigmoid(theta[5])
    rho = 0.25 + 2.75 * torch.sigmoid(theta[6])
    mu_scale = torch.exp(torch.clamp(theta[7], -3.0, 3.0))
    if use_stai:
        eta_max = 0.92 * torch.sigmoid(theta[8])
        s_coda = torch.exp(torch.clamp(theta[9], math.log(0.5), math.log(250.0)))
        gamma_stai = 0.3 + 5.0 * torch.sigmoid(theta[10])
    else:
        eta_max = torch.tensor(0.0, dtype=theta.dtype, device=theta.device)
        s_coda = torch.tensor(12.0, dtype=theta.dtype, device=theta.device)
        gamma_stai = torch.tensor(2.0, dtype=theta.dtype, device=theta.device)
    beta = torch.exp(torch.clamp(theta[11], math.log(1.0), math.log(4.5)))
    return {
        "k0": k0, "alpha": alpha, "p": p, "c": c, "tau": tau,
        "d0": d0, "gamma_sp": gamma_sp, "rho": rho, "mu_scale": mu_scale,
        "eta_max": eta_max, "s_coda": s_coda, "gamma_stai": gamma_stai,
        "beta": beta,
    }


def _sig_np(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def unpack_theta_np(th: np.ndarray, use_stai: bool = True) -> dict:
    k0 = math.exp(min(max(float(th[0]), -10.0), 2.5))
    alpha = 0.2 + 3.0 * _sig_np(float(th[1]))
    p = 0.65 + 1.15 * _sig_np(float(th[2]))
    c = math.exp(min(max(float(th[3]), math.log(1e-5)), math.log(0.5)))
    tau = 365.0
    d0 = math.exp(min(max(float(th[4]), math.log(0.005)), math.log(100.0)))
    gamma_sp = 2.0 * _sig_np(float(th[5]))
    rho = 0.25 + 2.75 * _sig_np(float(th[6]))
    mu_scale = math.exp(min(max(float(th[7]), -3.0), 3.0))
    if use_stai:
        eta_max = 0.92 * _sig_np(float(th[8]))
        s_coda = math.exp(min(max(float(th[9]), math.log(0.5)), math.log(250.0)))
        gamma_stai = 0.3 + 5.0 * _sig_np(float(th[10]))
    else:
        eta_max = 0.0
        s_coda = 12.0
        gamma_stai = 2.0
    beta = math.exp(min(max(float(th[11]), math.log(1.0)), math.log(4.5)))
    return {
        "k0": k0, "alpha": alpha, "p": p, "c": c, "tau": tau,
        "d0": d0, "gamma_sp": gamma_sp, "rho": rho, "mu_scale": mu_scale,
        "eta_max": eta_max, "s_coda": s_coda, "gamma_stai": gamma_stai,
        "beta": beta,
    }


def audit_clamp_hijacking(thetas: list[list[float]], hijack_frac_threshold: float = 0.10) -> dict:
    """Audit all 12 physical parameters for clamp or sigmoid boundary saturation."""
    arr = np.asarray(thetas, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"Expected shape (N, 12), got {arr.shape}")
    clamp_specs = [
        (0, "k0", "clamp", -10.0, 2.5),
        (1, "alpha", "sigmoid", -4.595, 4.595),
        (2, "p", "sigmoid", -4.595, 4.595),
        (3, "c_days", "clamp", math.log(1e-5), math.log(0.5)),
        (4, "d0_km2", "clamp", math.log(0.005), math.log(100.0)),
        (5, "gamma_sp", "sigmoid", -4.595, 4.595),
        (6, "rho", "sigmoid", -4.595, 4.595),
        (7, "mu_scale", "clamp", -3.0, 3.0),
        (8, "eta_max", "sigmoid", -4.595, 4.595),
        (9, "s_coda_per_day", "clamp", math.log(0.5), math.log(250.0)),
        (10, "gamma_stai", "sigmoid", -4.595, 4.595),
        (11, "beta", "clamp", math.log(1.0), math.log(4.5)),
    ]
    phys_rows = [unpack_theta_np(row, use_stai=True) for row in arr]
    key_map = {
        "k0": "k0", "alpha": "alpha", "p": "p", "c_days": "c",
        "d0_km2": "d0", "gamma_sp": "gamma_sp", "rho": "rho", "mu_scale": "mu_scale",
        "eta_max": "eta_max", "s_coda_per_day": "s_coda", "gamma_stai": "gamma_stai", "beta": "beta",
    }

    per_param = {}
    hijacked_params = []
    for idx, pname, kind, lo, hi in clamp_specs:
        col = arr[:, idx]
        if kind == "clamp":
            margin = 0.01 * (hi - lo)
            f_lo = float(np.mean(col <= lo + margin))
            f_hi = float(np.mean(col >= hi - margin))
        else:
            f_lo = float(np.mean(col <= lo))
            f_hi = float(np.mean(col >= hi))
        tot_sat = f_lo + f_hi
        hijacked = bool(tot_sat > hijack_frac_threshold)
        if hijacked:
            hijacked_params.append(pname)
        pvals = np.array([pr[key_map[pname]] for pr in phys_rows], dtype=np.float64)
        per_param[pname] = {
            "phys_mean": float(np.mean(pvals)),
            "phys_std": float(np.std(pvals, ddof=1)) if len(pvals) > 1 else 0.0,
            "phys_p05": float(np.percentile(pvals, 5)),
            "phys_p50": float(np.percentile(pvals, 50)),
            "phys_p95": float(np.percentile(pvals, 95)),
            "frac_lower_clamp": round(f_lo, 4),
            "frac_upper_clamp": round(f_hi, 4),
            "frac_total_saturated": round(tot_sat, 4),
            "hijacked": hijacked,
        }
    return {
        "n_vectors_audited": int(len(arr)),
        "hijack_frac_threshold": hijack_frac_threshold,
        "n_hijacked_params": len(hijacked_params),
        "hijacked_params": hijacked_params,
        "pass": len(hijacked_params) == 0,
        "per_param": per_param,
    }


def _assoc_scan_1d(a: torch.Tensor, u: torch.Tensor, h_init: torch.Tensor) -> torch.Tensor:
    N = u.shape[0]
    if N == 0:
        return u
    u0 = u[0] + a[0] * h_init
    if N == 1:
        return u0.unsqueeze(0)
    u_cur = torch.cat([u0.unsqueeze(0), u[1:]], dim=0)
    a_cur = a
    d = 1
    while d < N:
        u_next = torch.cat([u_cur[:d], u_cur[d:] + a_cur[d:] * u_cur[:N - d]], dim=0)
        a_next = torch.cat([a_cur[:d], a_cur[d:] * a_cur[:N - d]], dim=0)
        u_cur, a_cur = u_next, a_next
        d *= 2
    return u_cur


def compute_coda_eta_trace(
    t_days: torch.Tensor,
    dm: torch.Tensor,
    s_coda: torch.Tensor,
    eta_max: torch.Tensor,
    use_stai: bool = True,
) -> torch.Tensor:
    N = t_days.shape[0]
    if (not use_stai) or N == 0:
        return torch.zeros(N, dtype=t_days.dtype, device=t_days.device)
    jump = torch.exp(torch.clamp(1.3 * dm, max=10.0)) * 0.02
    dt_prev = torch.cat([
        torch.zeros(1, dtype=t_days.dtype, device=t_days.device),
        torch.clamp(t_days[1:] - t_days[:-1], min=0.0),
    ])
    dec_step = torch.exp(-s_coda * dt_prev)
    h0 = torch.tensor(0.0, dtype=t_days.dtype, device=t_days.device)
    C_after = _assoc_scan_1d(dec_step, jump, h0)
    eta_after = eta_max * (1.0 - torch.exp(-torch.clamp(C_after, min=0.0, max=30.0)))
    return eta_after


def _eval_exact_spatial_trig(
    t_h_f64: torch.Tensor,
    xy_h: torch.Tensor,
    dm_h: torch.Tensor,
    kappa_h: torch.Tensor,
    d_h: torch.Tensor,
    rho: torch.Tensor,
    s_poles: torch.Tensor,
    w_poles: torch.Tensor,
    tgt_idx: torch.Tensor,
    f2b_params: Optional[dict] = None,
    chunk_tgt: int = 512,
) -> torch.Tensor:
    dev = xy_h.device
    dtype = xy_h.dtype
    M = int(tgt_idx.numel())
    out_chunks = []
    log_psi_grid = build_log_psi_grid(s_poles, w_poles)

    use_f2b = f2b_params is not None
    if use_f2b:
        ct = f2b_params["ct"]
        st = f2b_params["st"]
        inv_sx = f2b_params["inv_sx"]
        inv_sy = f2b_params["inv_sy"]
        pi_tip = f2b_params["pi_tip"]
        L_tip_h = f2b_params["L0"] * torch.exp(torch.clamp(f2b_params["gamma_L"] * dm_h, max=6.0))
        d_tip_h = torch.clamp(d_h * f2b_params["d_tip_scale"], min=1e-4, max=5e3)
        w_pos = f2b_params.get("w_pos", torch.tensor(0.5, dtype=dtype, device=dev))

    for b0 in range(0, M, chunk_tgt):
        b1 = min(b0 + chunk_tgt, M)
        idx_b = tgt_idx[b0:b1]
        max_i = int(idx_b.max().item())
        if max_i == 0:
            out_chunks.append(torch.zeros(b1 - b0, dtype=dtype, device=dev))
            continue

        ti = t_h_f64[idx_b][:, None]
        xi = xy_h[idx_b, 0:1]
        yi = xy_h[idx_b, 1:2]

        tj = t_h_f64[:max_i][None, :]
        xj = xy_h[:max_i, 0][None, :]
        yj = xy_h[:max_i, 1][None, :]
        j_arange = torch.arange(max_i, device=dev)[None, :]
        causal = j_arange < idx_b[:, None]

        dt_raw = ti - tj
        dt_ij = torch.where(
            causal,
            torch.clamp(dt_raw, min=1e-9).to(dtype=dtype),
            torch.ones_like(causal, dtype=dtype),
        )
        psi_ij = lookup_psi(dt_ij, log_psi_grid)

        dx = xi - xj
        dy = yi - yj
        dj = d_h[:max_i][None, :]
        kap = kappa_h[:max_i][None, :]

        if not use_f2b:
            r2 = dx * dx + dy * dy
            g_tot = (rho / (math.pi * dj)) * torch.pow(1.0 + r2 / dj, -(1.0 + rho))
        else:
            rx = ct * dx + st * dy
            ry = -st * dx + ct * dy
            ux = inv_sx * rx
            uy = inv_sy * ry
            r2 = ux * ux + uy * uy
            g_main = (rho / (math.pi * dj)) * torch.pow(1.0 + r2 / dj, -(1.0 + rho))
            L_t = L_tip_h[:max_i][None, :]
            d_t = d_tip_h[:max_i][None, :]
            r2_p = (ux - L_t) ** 2 + uy * uy
            r2_m = (ux + L_t) ** 2 + uy * uy
            g_tip = (rho / (math.pi * d_t)) * (
                w_pos * torch.pow(1.0 + r2_p / d_t, -(1.0 + rho))
                + (1.0 - w_pos) * torch.pow(1.0 + r2_m / d_t, -(1.0 + rho))
            )
            g_tot = (1.0 - pi_tip) * g_main + pi_tip * g_tip

        val = torch.where(causal, kap * psi_ij * g_tot, torch.zeros_like(psi_ij))
        out_chunks.append(torch.sum(val, dim=1))

    return torch.cat(out_chunks, dim=0)


def eval_sequence_ll(
    seq: dict,
    theta: torch.Tensor,
    t_start: float,
    t_end: float,
    use_stai: bool = True,
    f2b_params: Optional[dict] = None,
    return_details: bool = False,
) -> dict:
    dev = theta.device
    dtype = theta.dtype
    p = unpack_theta(theta, use_stai=use_stai)
    s_poles, w_poles = build_tapered_omori_poles(p["p"], p["c"], p["tau"], K=32, dt_max=200.0)

    cache_key = f"_dev_{dev}_{dtype}"
    if cache_key not in seq:
        seq[cache_key] = (
            seq["t_days"].to(device=dev, dtype=torch.float64),
            seq["xy_km"].to(device=dev, dtype=dtype),
            seq["dm"].to(device=dev, dtype=dtype),
            seq["p_bg"].to(device=dev, dtype=dtype),
        )
    t_all_f64, xy_all, dm_all, p_bg_all = seq[cache_key]
    mu_pre = float(seq["mu_pre_day"])

    hist_mask = (t_all_f64 >= -30.0) & (t_all_f64 < t_end)
    t_h_f64 = t_all_f64[hist_mask]
    t_h = t_h_f64.to(dtype=dtype)
    xy_h = xy_all[hist_mask]
    dm_h = dm_all[hist_mask]
    p_bg_h = p_bg_all[hist_mask]

    tgt_mask = (t_h_f64 >= t_start) & (t_h_f64 < t_end)
    tgt_idx = torch.nonzero(tgt_mask, as_tuple=False).squeeze(-1)
    n_tgt = int(tgt_idx.numel())

    kappa_h = p["k0"] * torch.exp(torch.clamp(p["alpha"] * dm_h, max=14.0))
    d_h = p["d0"] * torch.exp(torch.clamp(p["gamma_sp"] * dm_h, max=12.0))
    mu_rate = p["mu_scale"] * max(mu_pre, 1e-4)

    eta_after = compute_coda_eta_trace(t_h, dm_h, p["s_coda"], p["eta_max"], use_stai=use_stai)

    pre_idx = torch.nonzero(t_h_f64 < t_start, as_tuple=False).squeeze(-1)
    n_pre = int(pre_idx.numel())

    if n_pre > 0:
        dt_to_start = torch.clamp(t_start - t_h_f64[pre_idx], min=0.0).to(dtype=dtype)
        H_start = torch.sum(
            kappa_h[pre_idx, None] * torch.exp(-dt_to_start[:, None] * s_poles[None, :]),
            dim=0,
        )
        last_pre_i = int(pre_idx[-1].item())
        dt_coda_start = max(0.0, float(t_start) - float(t_h_f64[last_pre_i].item()))
        eta_at_start = eta_after[last_pre_i] * torch.exp(-p["s_coda"] * dt_coda_start)
    else:
        H_start = torch.zeros(32, dtype=dtype, device=dev)
        eta_at_start = torch.tensor(0.0, dtype=dtype, device=dev)

    beta = p["beta"]
    gamma_stai = p["gamma_stai"]
    s_coda = p["s_coda"]
    coda_factor = beta / (beta + gamma_stai)

    if n_tgt == 0:
        dt_win = torch.tensor(t_end - t_start, dtype=dtype, device=dev)
        A_0 = w_poles * H_start
        int_true = mu_rate * dt_win + torch.sum(A_0 * exact_exp_integral(s_poles, dt_win))
        if use_stai:
            d_0 = eta_at_start * coda_factor
            int_obs = int_true - d_0 * (
                mu_rate * exact_exp_integral(s_coda, dt_win)
                + torch.sum(A_0 * exact_exp_integral(s_poles + s_coda, dt_win))
            )
        else:
            int_obs = int_true
        return {
            "ll_total": -int_obs,
            "ll_time": -int_obs,
            "ll_space": torch.tensor(0.0, dtype=dtype, device=dev),
            "ll_mag": torch.tensor(0.0, dtype=dtype, device=dev),
            "lambda_obs": int_obs,
            "lambda_true": int_true,
            "n_tgt": 0,
        }

    t_tgt_f64 = t_h_f64[tgt_idx]
    dm_tgt = dm_h[tgt_idx]
    kap_tgt = kappa_h[tgt_idx]
    eta_after_tgt = eta_after[tgt_idx]

    t_starts_int = torch.cat([torch.tensor([t_start], dtype=torch.float64, device=dev), t_tgt_f64])
    t_ends_int = torch.cat([t_tgt_f64, torch.tensor([t_end], dtype=torch.float64, device=dev)])
    dt_int = torch.clamp(t_ends_int - t_starts_int, min=0.0).to(dtype=dtype)

    dt_step_tgt = dt_int[:-1]
    a_scan = torch.exp(-dt_step_tgt[:, None] * s_poles[None, :])
    u_scan = kap_tgt[:, None].expand(n_tgt, 32)
    H_after_tgt = _assoc_scan_1d(a_scan, u_scan, H_start)
    H_at_ta = torch.cat([H_start.unsqueeze(0), H_after_tgt], dim=0)
    A_ta = w_poles[None, :] * H_at_ta

    lam_true_t = mu_rate + torch.sum(
        A_ta[:-1] * torch.exp(-dt_int[:-1, None] * s_poles[None, :]), dim=1
    )
    int_true_all = mu_rate * dt_int + torch.sum(
        A_ta * exact_exp_integral(s_poles[None, :], dt_int[:, None]), dim=1
    )

    if use_stai:
        eta_at_ta = torch.cat([eta_at_start.unsqueeze(0), eta_after_tgt], dim=0)
        d_at_ta = eta_at_ta * coda_factor
        int_coda_mu = exact_exp_integral(s_coda, dt_int)
        int_coda_k = exact_exp_integral(s_poles[None, :] + s_coda, dt_int[:, None])
        int_obs_all = int_true_all - d_at_ta * (
            mu_rate * int_coda_mu + torch.sum(A_ta * int_coda_k, dim=1)
        )
        decay_coda_tgt = torch.exp(-s_coda * dt_int[:-1])
        eta_at_ti = eta_at_ta[:-1] * decay_coda_tgt
        d_at_ti = d_at_ta[:-1] * decay_coda_tgt
        Z_det_ti = torch.clamp(1.0 - d_at_ti, min=1e-5)
        lam_obs_t = lam_true_t * Z_det_ti
        q_det_m = torch.clamp(1.0 - eta_at_ti * torch.exp(-gamma_stai * dm_tgt), min=1e-6)
        ll_mag_vec = torch.log(beta) - beta * dm_tgt + torch.log(q_det_m) - torch.log(Z_det_ti)
    else:
        int_obs_all = int_true_all
        lam_obs_t = lam_true_t
        ll_mag_vec = torch.log(beta) - beta * dm_tgt

    lambda_obs_total = torch.sum(int_obs_all)
    lambda_true_total = torch.sum(int_true_all)
    ll_time_total = torch.sum(torch.log(torch.clamp(lam_obs_t, min=1e-30))) - lambda_obs_total
    ll_mag_total = torch.sum(ll_mag_vec)

    p_bg_tgt = p_bg_h[tgt_idx]
    rho = p["rho"]

    trig_st = _eval_exact_spatial_trig(
        t_h_f64, xy_h, dm_h, kappa_h, d_h, rho, s_poles, w_poles,
        tgt_idx, f2b_params=f2b_params,
    )
    lam_true_st = mu_rate * p_bg_tgt + trig_st
    ll_space_vec = torch.log(torch.clamp(lam_true_st, min=1e-30)) - torch.log(torch.clamp(lam_true_t, min=1e-30))
    ll_space_total = torch.sum(ll_space_vec)

    ll_total = ll_time_total + ll_space_total + ll_mag_total

    out = {
        "ll_total": ll_total,
        "ll_time": ll_time_total,
        "ll_space": ll_space_total,
        "ll_mag": ll_mag_total,
        "lambda_obs": lambda_obs_total,
        "lambda_true": lambda_true_total,
        "n_tgt": n_tgt,
    }
    if return_details:
        out["lam_obs_t"] = lam_obs_t
        out["lam_true_t"] = lam_true_t
        out["ll_space_vec"] = ll_space_vec
        out["ll_mag_vec"] = ll_mag_vec
        out["int_obs_all"] = int_obs_all
        out["A_ta"] = A_ta
        out["dt_int"] = dt_int
        out["eta_at_ta"] = eta_at_ta if use_stai else torch.zeros_like(dt_int)
        out["params"] = p
        out["s_poles"] = s_poles
        out["w_poles"] = w_poles
    return out


@torch.no_grad()
def verify_compensator_and_spatial_integral(
    seq: dict,
    theta: torch.Tensor,
    t_start: float,
    t_end: float,
    use_stai: bool = True,
    f2b_params: Optional[dict] = None,
    n_quad_per_int: int = 32,
) -> dict:
    res = eval_sequence_ll(seq, theta, t_start, t_end, use_stai=use_stai, f2b_params=f2b_params, return_details=True)
    dev = theta.device
    dtype = theta.dtype
    p = res["params"]
    s_poles, w_poles = res["s_poles"], res["w_poles"]
    mu_rate = p["mu_scale"] * max(float(seq["mu_pre_day"]), 1e-4)
    coda_factor = p["beta"] / (p["beta"] + p["gamma_stai"])

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad_per_int)
    u_q = torch.tensor(0.5 * (gl_x + 1.0), dtype=dtype, device=dev)
    w_q = torch.tensor(0.5 * gl_w, dtype=dtype, device=dev)

    if res["n_tgt"] == 0:
        ratio_t = 1.0
    else:
        dt_int = res["dt_int"]
        A_ta = res["A_ta"]
        eta_at_ta = res["eta_at_ta"]
        tau_mat = dt_int[:, None] * u_q[None, :]
        lam_true_q = mu_rate + torch.sum(
            A_ta[:, None, :] * torch.exp(-tau_mat[:, :, None] * s_poles[None, None, :]),
            dim=-1,
        )
        if use_stai:
            eta_q = eta_at_ta[:, None] * torch.exp(-p["s_coda"] * tau_mat)
            Z_q = 1.0 - eta_q * coda_factor
            lam_obs_q = lam_true_q * Z_q
        else:
            lam_obs_q = lam_true_q
        lambda_num = float(torch.sum(dt_int[:, None] * lam_obs_q * w_q[None, :]).item())
        lambda_ana = float(res["lambda_obs"].item())
        ratio_t = lambda_ana / max(lambda_num, 1e-30)

    rho = float(p["rho"].item())
    d_test = float((p["d0"] * torch.exp(p["gamma_sp"] * 2.0)).item())
    gx_r, gw_r = np.polynomial.legendre.leggauss(64)
    u_r = 0.25 * math.pi * (gx_r + 1.0)
    du_r = 0.25 * math.pi * gw_r
    r_grid = math.sqrt(d_test) * np.tan(u_r)
    dr_grid = math.sqrt(d_test) / (np.cos(u_r) ** 2) * du_r

    ang = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    dang = 2.0 * math.pi / 64.0
    R, TH = np.meshgrid(r_grid, ang, indexing="ij")
    DX = R * np.cos(TH)
    DY = R * np.sin(TH)
    W2D = (r_grid * dr_grid)[:, None] * dang

    if f2b_params is None:
        r2 = DX * DX + DY * DY
        g_val = (rho / (math.pi * d_test)) * (1.0 + r2 / d_test) ** (-(1.0 + rho))
    else:
        ct = float(f2b_params["ct"].item())
        st = float(f2b_params["st"].item())
        inv_sx = float(f2b_params["inv_sx"].item())
        inv_sy = float(f2b_params["inv_sy"].item())
        pi_tip = float(f2b_params["pi_tip"].item())
        L_t = float((f2b_params["L0"] * torch.exp(f2b_params["gamma_L"] * 2.0)).item())
        d_t = max(1e-4, min(5e3, d_test * float(f2b_params["d_tip_scale"].item())))
        rx = ct * DX + st * DY
        ry = -st * DX + ct * DY
        ux = inv_sx * rx
        uy = inv_sy * ry
        r2 = ux * ux + uy * uy
        g_main = (rho / (math.pi * d_test)) * (1.0 + r2 / d_test) ** (-(1.0 + rho))
        r2_p = (ux - L_t) ** 2 + uy * uy
        r2_m = (ux + L_t) ** 2 + uy * uy
        w_pos_f = float(f2b_params["w_pos"].item()) if "w_pos" in f2b_params else 0.5
        g_tip = (rho / (math.pi * d_t)) * (
            w_pos_f * (1.0 + r2_p / d_t) ** (-(1.0 + rho))
            + (1.0 - w_pos_f) * (1.0 + r2_m / d_t) ** (-(1.0 + rho))
        )
        g_val = (1.0 - pi_tip) * g_main + pi_tip * g_tip

    sp_int = float(np.sum(g_val * W2D))
    return {
        "lambda_ratio": ratio_t,
        "spatial_2d_integral": sp_int,
        "pass_g0": (abs(ratio_t - 1.0) < 1e-4) and (abs(sp_int - 1.0) < 1e-4),
    }


def sample_stai_dm(rng: np.random.Generator, beta: float, eta_t: float, gamma_stai: float) -> float:
    for _ in range(64):
        dm = rng.exponential(1.0 / beta)
        if rng.random() < (1.0 - eta_t * math.exp(-gamma_stai * dm)):
            return float(dm)
    return float(rng.exponential(1.0 / beta))


SM_MAG_EDGES = np.array([0.0, 0.5, 1.0, 1.5, 2.5, 5.25], dtype=np.float64)


def evaluate_csep_from_sims(
    xy_obs: np.ndarray,
    dm_obs: np.ndarray,
    sim_counts: np.ndarray,
    sim_sp_all: np.ndarray,
    sim_mg_all: np.ndarray,
    radius_km: float,
    is_post_pred: bool = True,
    sim_sm_all: Optional[np.ndarray] = None,
) -> dict:
    """Zero-drop CSEP N, S, M, L (spatial & optional joint space-magnitude) evaluator."""
    n_sims = int(len(sim_counts))
    n_obs = int(len(dm_obs))
    n_grid = int(sim_sp_all.shape[1])
    grid_edges = np.linspace(-radius_km, radius_km, n_grid + 1)
    mag_edges = np.arange(0.0, 5.25, 0.25)

    if n_obs == 0:
        obs_sp = np.zeros((n_grid, n_grid), dtype=np.float64)
        obs_mg = np.zeros(len(mag_edges) - 1, dtype=np.float64)
        obs_sm = np.zeros((n_grid, n_grid, len(SM_MAG_EDGES) - 1), dtype=np.float64)
    else:
        xc = np.clip(xy_obs[:, 0], -radius_km + 1e-6, radius_km - 1e-6)
        yc = np.clip(xy_obs[:, 1], -radius_km + 1e-6, radius_km - 1e-6)
        obs_sp, _, _ = np.histogram2d(xc, yc, bins=[grid_edges, grid_edges])
        mc = np.clip(dm_obs, 0.0, mag_edges[-1] - 1e-6)
        obs_mg, _ = np.histogram(mc, bins=mag_edges)
        obs_mg = obs_mg.astype(np.float64)
        if sim_sm_all is not None:
            pts3 = np.column_stack([xc, yc, np.clip(dm_obs, 0.0, SM_MAG_EDGES[-1] - 1e-6)])
            obs_sm, _ = np.histogramdd(pts3, bins=[grid_edges, grid_edges, SM_MAG_EDGES])
        else:
            obs_sm = None

    eps_sp = 1e-5 / float(n_grid * n_grid)
    eps_mg = 1e-5 / len(obs_mg)
    mean_sp = np.mean(sim_sp_all, axis=0) + eps_sp
    mean_mg = np.mean(sim_mg_all, axis=0) + eps_mg
    exp_N = float(np.mean(sim_counts))

    d1 = float(np.mean(sim_counts >= n_obs))
    d2 = float(np.mean(sim_counts <= n_obs))
    n_pass = (d1 >= 0.025) and (d2 >= 0.025)

    def poisson_ll(obs_g, rate_g):
        return float(np.sum(obs_g * np.log(rate_g) - rate_g - _log_factorial_arr(obs_g)))

    def multinomial_ll(obs_g, rate_g):
        n_e = float(np.sum(obs_g))
        if n_e <= 0:
            return 0.0
        p_g = rate_g / float(np.sum(rate_g))
        return float(np.sum(obs_g * np.log(p_g)) / n_e)

    obs_L = poisson_ll(obs_sp, mean_sp)
    sim_L = np.array([poisson_ll(sim_sp_all[i], mean_sp) for i in range(n_sims)])
    q_L = float(np.mean(sim_L <= obs_L))
    l_pass = q_L >= 0.05

    if n_obs > 0:
        obs_S = multinomial_ll(obs_sp, mean_sp)
        sim_S = np.array([multinomial_ll(sim_sp_all[i], mean_sp) for i in range(n_sims) if sim_counts[i] > 0])
        q_S = float(np.mean(sim_S <= obs_S)) if len(sim_S) > 0 else 1.0
        s_pass = q_S >= 0.05

        obs_M = multinomial_ll(obs_mg, mean_mg)
        sim_M = np.array([multinomial_ll(sim_mg_all[i], mean_mg) for i in range(n_sims) if sim_counts[i] > 0])
        q_M = float(np.mean(sim_M <= obs_M)) if len(sim_M) > 0 else 1.0
        m_pass = q_M >= 0.05
    else:
        q_S, s_pass = 1.0, True
        q_M, m_pass = 1.0, True

    out = {
        "n_obs": n_obs,
        "exp_N": exp_N,
        "n_obs_dropped_inf": 0,
        "post_pred": bool(is_post_pred),
        "n_grid": n_grid,
        "N_pass": bool(n_pass),
        "S_pass": bool(s_pass),
        "M_pass": bool(m_pass),
        "L_pass": bool(l_pass),
        "all4_pass": bool(n_pass and s_pass and m_pass and l_pass),
        "pass_rate_4": 0.25 * (int(n_pass) + int(s_pass) + int(m_pass) + int(l_pass)),
        "q_N_d1": d1, "q_N_d2": d2, "q_S": q_S, "q_M": q_M, "q_L": q_L,
    }
    if sim_sm_all is not None and obs_sm is not None:
        n_cells_sm = float(n_grid * n_grid * (len(SM_MAG_EDGES) - 1))
        mean_sm = np.mean(sim_sm_all, axis=0, dtype=np.float64) + (1e-5 / n_cells_sm)
        obs_L_sm = poisson_ll(obs_sm, mean_sm)
        sim_L_sm = np.array([poisson_ll(sim_sm_all[i].astype(np.float64), mean_sm) for i in range(n_sims)])
        q_L_sm = float(np.mean(sim_L_sm <= obs_L_sm))
        l_sm_pass = q_L_sm >= 0.05
        out["L_sm_pass"] = bool(l_sm_pass)
        out["q_L_sm"] = q_L_sm
        out["all4_sm_pass"] = bool(n_pass and s_pass and m_pass and l_sm_pass)
        out["pass_rate_4_sm"] = 0.25 * (int(n_pass) + int(s_pass) + int(m_pass) + int(l_sm_pass))
    return out


def branching_ratio_365d(theta_np: np.ndarray, dm_max: float = 5.0) -> float:
    """Compute the 365-day tapered ETAS branching ratio E[kappa(dm)] * int_0^365 psi(t) dt."""
    pt = unpack_theta_np(np.asarray(theta_np, dtype=np.float64), use_stai=True)
    s_np, w_np = build_tapered_omori_poles_np(pt["p"], pt["c"], pt["tau"], K=32, dt_max=200.0)
    int_psi = float(np.sum(w_np * (1.0 - np.exp(-s_np * 365.0)) / np.maximum(s_np, 1e-12)))
    diff = pt["beta"] - pt["alpha"]
    if abs(diff) < 1e-6:
        e_exp = pt["beta"] * dm_max
    else:
        e_exp = (pt["beta"] / diff) * (1.0 - math.exp(-diff * dm_max))
    return float(pt["k0"] * e_exp * int_psi)


def simulate_sequence_csep(
    seq_np: dict,
    theta_np: np.ndarray,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    use_stai: bool = True,
    f2b_np: Optional[dict] = None,
    theta_sigma_np: Optional[np.ndarray] = None,
    theta_cov_np: Optional[np.ndarray] = None,
    cov_update_idx: Optional[list[int]] = None,
    extra_diag_idx: Optional[list[int]] = None,
    extra_diag_sigma: Optional[np.ndarray] = None,
    seed_thetas_list: Optional[list[np.ndarray]] = None,
    seed_sigmas_list: Optional[list[np.ndarray]] = None,
    subcritical_filter: bool = False,
    max_sd_cap: Optional[float] = None,
    grid_sizes: tuple[int, ...] = (12,),
    compute_space_mag_L: bool = False,
    seed: int = 42,
    max_events_per_sim: int = 2500,
) -> dict:
    """Lewis-Ogata thinning + piecewise-exponential closed-loop STAI CSEP simulator.

    Matches `eval_sequence_ll` on piecewise-exponential STAI decay and 15.0 km Gaussian KDE
    background, while enforcing the finite disk boundary D_R (discarding offspring outside R).
    """
    rng = np.random.default_rng(seed)
    theta_base = np.asarray(theta_np, dtype=np.float64)
    R_seq = float(seq_np["radius_km"])
    mu_pre = max(float(seq_np["mu_pre_day"]), 1e-4)

    t_all = seq_np["t_days"]
    xy_all = seq_np["xy_km"]
    dm_all = seq_np["dm"]

    h_mask = (t_all >= -30.0) & (t_all < t_start)
    t_hist = t_all[h_mask]
    xy_hist = xy_all[h_mask]
    dm_hist = dm_all[h_mask]
    dt_hist_start = np.maximum(t_start - t_hist, 0.0)
    jump_hist = np.exp(np.clip(1.3 * dm_hist, -20.0, 10.0)) * 0.02

    o_mask = (t_all >= t_start) & (t_all < t_end)
    xy_obs = xy_all[o_mask]
    dm_obs = dm_all[o_mask]
    bg_xy_bank = seq_np["pre_bg_xy"]

    grid_edges_by_g = {g: np.linspace(-R_seq, R_seq, g + 1) for g in grid_sizes}
    mag_edges = np.arange(0.0, 5.25, 0.25)
    n_sm_mag = len(SM_MAG_EDGES) - 1

    def grid_spatial(xy_arr, g: int):
        if len(xy_arr) == 0:
            return np.zeros((g, g), dtype=np.float32)
        xc = np.clip(xy_arr[:, 0], -R_seq + 1e-6, R_seq - 1e-6)
        yc = np.clip(xy_arr[:, 1], -R_seq + 1e-6, R_seq - 1e-6)
        H2, _, _ = np.histogram2d(xc, yc, bins=[grid_edges_by_g[g], grid_edges_by_g[g]])
        return H2.astype(np.float32)

    def grid_space_mag(xy_arr, dm_arr, g: int):
        if len(xy_arr) == 0:
            return np.zeros((g, g, n_sm_mag), dtype=np.float32)
        xc = np.clip(xy_arr[:, 0], -R_seq + 1e-6, R_seq - 1e-6)
        yc = np.clip(xy_arr[:, 1], -R_seq + 1e-6, R_seq - 1e-6)
        mc = np.clip(dm_arr, 0.0, SM_MAG_EDGES[-1] - 1e-6)
        H3, _ = np.histogramdd(
            np.column_stack([xc, yc, mc]),
            bins=[grid_edges_by_g[g], grid_edges_by_g[g], SM_MAG_EDGES],
        )
        return H3.astype(np.float32)

    def grid_mag(dm_arr):
        if len(dm_arr) == 0:
            return np.zeros(len(mag_edges) - 1, dtype=np.float64)
        mc = np.clip(dm_arr, 0.0, mag_edges[-1] - 1e-6)
        Hm, _ = np.histogram(mc, bins=mag_edges)
        return Hm.astype(np.float64)

    is_post_pred = (
        (seed_thetas_list is not None and seed_sigmas_list is not None)
        or (theta_cov_np is not None and cov_update_idx is not None)
        or (theta_sigma_np is not None)
    )

    if seed_thetas_list is not None and seed_sigmas_list is not None:
        # True multi-seed posterior mixture (e.g., 200 sims/seed * 5 seeds = 1,000 sims)
        n_seeds = len(seed_thetas_list)
        per_seed = n_sims // n_seeds
        rem = n_sims - per_seed * n_seeds
        chunks = []
        for si in range(n_seeds):
            ns = per_seed + (1 if si < rem else 0)
            th_s = np.asarray(seed_thetas_list[si], dtype=np.float64)
            sg_s = np.asarray(seed_sigmas_list[si], dtype=np.float64)
            half = (ns + 1) // 2
            zh = rng.standard_normal((half, 12))
            za = np.vstack([zh, -zh])[:ns]
            chunks.append(th_s[None, :] + np.clip(za * sg_s[None, :], -2.2, 2.2))
        thetas_sim = np.vstack(chunks)
    elif theta_cov_np is not None and cov_update_idx is not None:
        D = len(cov_update_idx)
        cov_arr = np.asarray(theta_cov_np, dtype=np.float64)
        cov_arr = 0.5 * (cov_arr + cov_arr.T)
        if max_sd_cap is not None:
            sd_diag = np.sqrt(np.maximum(np.diag(cov_arr), 1e-12))
            sc_cap = np.minimum(1.0, float(max_sd_cap) / sd_diag)
            cov_arr = cov_arr * np.outer(sc_cap, sc_cap)
        try:
            L_cov = np.linalg.cholesky(cov_arr + 1e-6 * np.eye(D))
        except np.linalg.LinAlgError:
            evals, evecs = np.linalg.eigh(cov_arr)
            evals = np.clip(evals, 1e-6, 10.0)
            L_cov = evecs @ np.diag(np.sqrt(evals))
        idx_arr = np.asarray(cov_update_idx, dtype=np.int64)
        has_extra = (extra_diag_idx is not None and extra_diag_sigma is not None and len(extra_diag_idx) > 0)
        ex_idx = np.asarray(extra_diag_idx, dtype=np.int64) if has_extra else None
        ex_sig = np.asarray(extra_diag_sigma, dtype=np.float64) if has_extra else None
        if has_extra and max_sd_cap is not None:
            ex_sig = np.minimum(ex_sig, float(max_sd_cap))

        if subcritical_filter:
            thetas_sim = np.empty((n_sims, 12), dtype=np.float64)
            for si in range(n_sims):
                cand = theta_base.copy()
                accepted = False
                for _ in range(50):
                    z_one = rng.standard_normal(D)
                    cand = theta_base.copy()
                    cand[idx_arr] += np.clip(L_cov @ z_one, -2.5, 2.5)
                    if has_extra:
                        cand[ex_idx] += np.clip(rng.standard_normal(len(ex_idx)) * ex_sig, -2.2, 2.2)
                    if branching_ratio_365d(cand) < 1.0:
                        accepted = True
                        break
                if not accepted:
                    # Strictly project onto the subcritical domain (BR_365d < 1.0) via K0 rescaling
                    br = branching_ratio_365d(cand)
                    if br >= 1.0:
                        cand[0] = max(math.log(1e-4) + 1e-6, cand[0] - math.log(br / 0.98))
                        br = branching_ratio_365d(cand)
                        if br >= 1.0:
                            # If still >= 1 at lower K0 bound, gently damp alpha until strictly subcritical
                            for _ in range(20):
                                cand[1] -= 0.15
                                if branching_ratio_365d(cand) < 1.0:
                                    break
                thetas_sim[si] = cand
        else:
            half = (n_sims + 1) // 2
            z_half = rng.standard_normal((half, D))
            z_all = np.vstack([z_half, -z_half])[:n_sims]
            thetas_sim = np.tile(theta_base, (n_sims, 1))
            steps = np.clip(z_all @ L_cov.T, -2.5, 2.5)
            thetas_sim[:, idx_arr] += steps
            if has_extra:
                ze_h = rng.standard_normal((half, len(ex_idx)))
                ze_a = np.vstack([ze_h, -ze_h])[:n_sims]
                thetas_sim[:, ex_idx] += np.clip(ze_a * ex_sig[None, :], -2.2, 2.2)
    elif theta_sigma_np is not None:
        sig = np.asarray(theta_sigma_np, dtype=np.float64)
        half = (n_sims + 1) // 2
        z_half = rng.standard_normal((half, 12))
        z_all = np.vstack([z_half, -z_half])[:n_sims]
        steps = np.clip(z_all * sig[None, :], -2.2, 2.2)
        thetas_sim = theta_base[None, :] + steps
    else:
        thetas_sim = None

    if thetas_sim is not None:
        br_arr = np.array([branching_ratio_365d(thetas_sim[i]) for i in range(n_sims)], dtype=np.float64)
    else:
        br_arr = np.full(n_sims, branching_ratio_365d(theta_base), dtype=np.float64)
    n_supercritical = int(np.sum(br_arr >= 1.0))
    frac_br_ge_2 = float(np.mean(br_arr >= 2.0))
    frac_br_ge_5 = float(np.mean(br_arr >= 5.0))
    br_p50, br_p90, br_p99, br_max = [float(v) for v in np.percentile(br_arr, [50, 90, 99, 100])]

    p0 = unpack_theta_np(theta_base, use_stai=use_stai)
    s0, w0 = build_tapered_omori_poles_np(p0["p"], p0["c"], p0["tau"], K=32, dt_max=200.0)
    if len(t_hist) > 512:
        score_h = p0["k0"] * np.exp(np.clip(p0["alpha"] * dm_hist, -20.0, 14.0)) * np.sum(
            np.exp(-np.maximum(dt_hist_start, 1e-6)[:, None] * s0[None, :]) * w0[None, :], axis=1
        )
        top_h = np.argsort(score_h)[-512:]
        t_h_sub = t_hist[top_h]
        xy_h_sub = xy_hist[top_h]
        dm_h_sub = dm_hist[top_h]
    else:
        t_h_sub = t_hist
        xy_h_sub = xy_hist
        dm_h_sub = dm_hist

    n_h_sub = len(t_h_sub)
    max_tot = n_h_sub + max_events_per_sim
    buf_t = np.empty(max_tot, dtype=np.float64)
    buf_xy = np.empty((max_tot, 2), dtype=np.float64)
    buf_dm = np.empty(max_tot, dtype=np.float64)
    buf_kap = np.empty(max_tot, dtype=np.float64)
    buf_d = np.empty(max_tot, dtype=np.float64)
    if n_h_sub > 0:
        buf_t[:n_h_sub] = t_h_sub
        buf_xy[:n_h_sub] = xy_h_sub
        buf_dm[:n_h_sub] = dm_h_sub

    sim_counts = np.zeros(n_sims, dtype=np.float64)
    sim_sp_by_g = {g: np.zeros((n_sims, g, g), dtype=np.float32) for g in grid_sizes}
    sim_sm_by_g = (
        {g: np.zeros((n_sims, g, g, n_sm_mag), dtype=np.float32) for g in grid_sizes}
        if compute_space_mag_L else None
    )
    sim_mg_all = np.zeros((n_sims, len(mag_edges) - 1), dtype=np.float64)

    def prepare_sim_params(th_vec: np.ndarray):
        pt = unpack_theta_np(th_vec, use_stai=use_stai)
        s_np, w_np = build_tapered_omori_poles_np(pt["p"], pt["c"], pt["tau"], K=32, dt_max=200.0)
        k0 = pt["k0"]
        alpha = pt["alpha"]
        p_om = pt["p"]
        c_om = pt["c"]
        tau_om = pt["tau"]
        d0 = pt["d0"]
        gamma_sp = pt["gamma_sp"]
        rho = pt["rho"]
        mu_rate = pt["mu_scale"] * mu_pre
        eta_max = pt["eta_max"]
        s_coda = pt["s_coda"]
        gamma_stai = pt["gamma_stai"]
        beta = pt["beta"]
        coda_factor = beta / (beta + gamma_stai)
        if len(t_hist) > 0:
            kap_h = k0 * np.exp(np.clip(alpha * dm_hist, -20.0, 14.0))
            H_st = np.sum(kap_h[:, None] * np.exp(-dt_hist_start[:, None] * s_np[None, :]), axis=0)
            C_st = float(np.sum(jump_hist * np.exp(-s_coda * dt_hist_start)))
        else:
            H_st = np.zeros(32, dtype=np.float64)
            C_st = 0.0
        kap_sub = k0 * np.exp(np.clip(alpha * dm_h_sub, -20.0, 14.0)) if n_h_sub > 0 else np.empty(0)
        d_sub = d0 * np.exp(np.clip(gamma_sp * dm_h_sub, -20.0, 12.0)) if n_h_sub > 0 else np.empty(0)
        return (
            k0, alpha, p_om, c_om, tau_om, d0, gamma_sp, rho, mu_rate,
            eta_max, s_coda, gamma_stai, beta, coda_factor, s_np, w_np, H_st, C_st, kap_sub, d_sub,
        )

    fixed_pack = None if is_post_pred else prepare_sim_params(theta_base)
    n_runaway_sims = 0

    for s_idx in range(n_sims):
        pack = prepare_sim_params(thetas_sim[s_idx]) if is_post_pred else fixed_pack
        (
            k0, alpha, p_om, c_om, tau_om, d0, gamma_sp, rho, mu_rate,
            eta_max, s_coda, gamma_stai, beta, coda_factor, s_np, w_np, H_start, C_start, kap_sub, d_sub,
        ) = pack

        if n_h_sub > 0:
            buf_kap[:n_h_sub] = kap_sub
            buf_d[:n_h_sub] = d_sub

        t_cur = t_start
        H_cur = H_start.copy()
        C_cur = C_start
        eta_cur = eta_max * (1.0 - math.exp(-min(C_start, 30.0))) if use_stai else 0.0
        n_cur = n_h_sub
        n_sim = 0
        n_prop = 0
        max_props = 12000
        hit_runaway = False

        while t_cur < t_end and n_sim < max_events_per_sim and n_prop < max_props:
            n_prop += 1
            lam_true_cur = mu_rate + float(np.dot(w_np, H_cur))
            if lam_true_cur <= 1e-12:
                break
            if lam_true_cur > 1e5:
                hit_runaway = True
                break
            dt_step = rng.exponential(1.0 / lam_true_cur)
            t_prop = t_cur + dt_step
            if t_prop >= t_end:
                break

            dec = np.exp(-s_np * dt_step)
            H_prop = H_cur * dec
            coda_dec = math.exp(-s_coda * dt_step)
            C_prop = C_cur * coda_dec
            lam_true_prop = mu_rate + float(np.dot(w_np, H_prop))

            if use_stai:
                # Piecewise-exponential inter-event STAI decay matching eval_sequence_ll identically
                eta_prop = eta_cur * coda_dec
                Z_prop = max(1e-5, 1.0 - eta_prop * coda_factor)
            else:
                eta_prop = 0.0
                Z_prop = 1.0

            lam_obs_prop = lam_true_prop * Z_prop
            t_cur = t_prop
            H_cur = H_prop
            C_cur = C_prop
            eta_cur = eta_prop

            if rng.random() * lam_true_cur <= lam_obs_prop:
                dm_new = sample_stai_dm(rng, beta, eta_prop, gamma_stai) if use_stai else float(rng.exponential(1.0 / beta))
                dm_new = min(dm_new, 5.0)

                u_bg = rng.random() * lam_true_prop
                if u_bg <= mu_rate or n_cur == 0:
                    if len(bg_xy_bank) > 0 and rng.random() < 0.7:
                        base = bg_xy_bank[rng.integers(0, len(bg_xy_bank))]
                        xy_new = base + rng.normal(0.0, 15.0, size=2)
                    else:
                        rad = R_seq * math.sqrt(rng.random())
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        xy_new = np.array([rad * math.cos(ang), rad * math.sin(ang)])
                else:
                    dt_p = np.maximum(t_cur - buf_t[:n_cur], 1e-9)
                    psi_p = ((dt_p + c_om) ** (-p_om)) * np.exp(-dt_p / tau_om)
                    weights = buf_kap[:n_cur] * psi_p
                    w_sum = float(np.sum(weights))
                    if w_sum > 0.0:
                        cdf = np.cumsum(weights)
                        p_idx = int(np.searchsorted(cdf, rng.random() * w_sum))
                        if p_idx >= n_cur:
                            p_idx = n_cur - 1
                        d_j = float(buf_d[p_idx])
                        dm_j = float(buf_dm[p_idx])
                        u_r = max(rng.random(), 1e-12)
                        if f2b_np is None:
                            r_off = math.sqrt(d_j * (u_r ** (-1.0 / rho) - 1.0))
                            ang = rng.uniform(0.0, 2.0 * math.pi)
                            off = np.array([r_off * math.cos(ang), r_off * math.sin(ang)])
                        else:
                            if rng.random() < f2b_np["pi_tip"]:
                                L_t = f2b_np["L0"] * math.exp(min(6.0, f2b_np["gamma_L"] * dm_j))
                                d_t = max(1e-4, min(5e3, d_j * f2b_np["d_tip_scale"]))
                                r_off = math.sqrt(d_t * (u_r ** (-1.0 / rho) - 1.0))
                                ang = rng.uniform(0.0, 2.0 * math.pi)
                                sign = 1.0 if rng.random() < f2b_np.get("w_pos", 0.5) else -1.0
                                ux = sign * L_t + r_off * math.cos(ang)
                                uy = r_off * math.sin(ang)
                            else:
                                r_off = math.sqrt(d_j * (u_r ** (-1.0 / rho) - 1.0))
                                ang = rng.uniform(0.0, 2.0 * math.pi)
                                ux = r_off * math.cos(ang)
                                uy = r_off * math.sin(ang)
                            rx = ux / f2b_np["inv_sx"]
                            ry = uy / f2b_np["inv_sy"]
                            ct, st = f2b_np["ct"], f2b_np["st"]
                            off = np.array([ct * rx - st * ry, st * rx + ct * ry])
                        xy_new = buf_xy[p_idx] + off
                    else:
                        xy_new = np.zeros(2)

                if math.hypot(xy_new[0], xy_new[1]) <= R_seq:
                    buf_t[n_cur] = t_cur
                    buf_xy[n_cur] = xy_new
                    buf_dm[n_cur] = dm_new
                    kap_new = k0 * math.exp(min(14.0, alpha * dm_new))
                    d_new = d0 * math.exp(min(12.0, gamma_sp * dm_new))
                    buf_kap[n_cur] = kap_new
                    buf_d[n_cur] = d_new
                    n_cur += 1
                    n_sim += 1
                    H_cur = H_cur + kap_new
                    C_cur = C_cur + math.exp(min(10.0, 1.3 * dm_new)) * 0.02
                    if use_stai:
                        eta_cur = eta_max * (1.0 - math.exp(-min(C_cur, 30.0)))

        if hit_runaway:
            n_runaway_sims += 1
            sim_counts[s_idx] = max_events_per_sim
            n_gen = n_cur - n_h_sub
            if n_gen > 0:
                scale_run = float(max_events_per_sim) / float(n_gen)
                xy_src = buf_xy[n_h_sub:n_cur]
                dm_src = buf_dm[n_h_sub:n_cur]
                for g in grid_sizes:
                    sim_sp_by_g[g][s_idx] = grid_spatial(xy_src, g) * scale_run
                    if sim_sm_by_g is not None:
                        sim_sm_by_g[g][s_idx] = grid_space_mag(xy_src, dm_src, g) * scale_run
                sim_mg_all[s_idx] = grid_mag(dm_src) * scale_run
            else:
                # Fallback to history spatial/mag footprint so runaway draw never creates an all-zero grid
                if n_h_sub > 0:
                    scale_h = float(max_events_per_sim) / float(n_h_sub)
                    xy_src = buf_xy[:n_h_sub]
                    dm_src = buf_dm[:n_h_sub]
                    for g in grid_sizes:
                        sim_sp_by_g[g][s_idx] = grid_spatial(xy_src, g) * scale_h
                        if sim_sm_by_g is not None:
                            sim_sm_by_g[g][s_idx] = grid_space_mag(xy_src, dm_src, g) * scale_h
                    sim_mg_all[s_idx] = grid_mag(dm_src) * scale_h
        else:
            sim_counts[s_idx] = n_sim
            if n_sim > 0:
                xy_src = buf_xy[n_h_sub:n_cur]
                dm_src = buf_dm[n_h_sub:n_cur]
                for g in grid_sizes:
                    sim_sp_by_g[g][s_idx] = grid_spatial(xy_src, g)
                    if sim_sm_by_g is not None:
                        sim_sm_by_g[g][s_idx] = grid_space_mag(xy_src, dm_src, g)
                sim_mg_all[s_idx] = grid_mag(dm_src)

    g_primary = grid_sizes[0]
    out = evaluate_csep_from_sims(
        xy_obs=xy_obs,
        dm_obs=dm_obs,
        sim_counts=sim_counts,
        sim_sp_all=sim_sp_by_g[g_primary].astype(np.float64),
        sim_mg_all=sim_mg_all,
        radius_km=R_seq,
        is_post_pred=is_post_pred,
        sim_sm_all=sim_sm_by_g[g_primary] if sim_sm_by_g is not None else None,
    )
    for g_extra in grid_sizes[1:]:
        out[f"grid_{g_extra}"] = evaluate_csep_from_sims(
            xy_obs=xy_obs,
            dm_obs=dm_obs,
            sim_counts=sim_counts,
            sim_sp_all=sim_sp_by_g[g_extra].astype(np.float64),
            sim_mg_all=sim_mg_all,
            radius_km=R_seq,
            is_post_pred=is_post_pred,
            sim_sm_all=sim_sm_by_g[g_extra] if sim_sm_by_g is not None else None,
        )
    out["n_runaway_sims"] = int(n_runaway_sims)
    out["n_supercritical_draws"] = int(n_supercritical)
    out["frac_supercritical"] = round(float(n_supercritical) / max(n_sims, 1), 4)
    out["frac_br_ge_2"] = round(frac_br_ge_2, 4)
    out["frac_br_ge_5"] = round(frac_br_ge_5, 4)
    out["br_p50"] = round(br_p50, 4)
    out["br_p90"] = round(br_p90, 4)
    out["br_p99"] = round(br_p99, 4)
    out["br_max"] = round(br_max, 4)
    return out
