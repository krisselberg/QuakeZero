"""Parametric ETAS+STAI global MLE, Empirical Bayes, and Laplace predictive baselines."""
from __future__ import annotations

import math

import numpy as np
import torch

from quakezero.etas_core import (
    build_tapered_omori_poles,
    build_tapered_omori_poles_np,
    default_init_theta,
    eval_sequence_ll,
    unpack_theta,
    unpack_theta_np,
    verify_compensator_and_spatial_integral,
)

IDX_OMI2P = [0, 2]
IDX_FULLEB = [0, 1, 2, 3, 4, 5, 8, 11]
IDX_NOBETA = [0, 1, 2, 3, 4, 5, 8]
IDX_EB11 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def _marginal_lse(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    mx = float(np.max(arr))
    return mx + math.log(float(np.mean(np.exp(arr - mx))))

ALL_P0_ARMS = [
    "B0_NoSTAI",
    "B0_STAI",
    "B0_Marginalized",
    "B1a_Omi2P_NoSTAI",
    "B1b_Omi2P_STAI",
    "B1c_FullEB_STAI",
    "B1d_Laplace_STAI",
    "B1_NoBetaUpdate_MAP",
    "B1_NoBetaUpdate",
    "B2_OracleLocal_STAI",
    "B2_OracleLocal_EB",
]


def fit_pooled_mle(
    train_seqs: list[dict],
    device: torch.device,
    dtype: torch.dtype,
    use_stai: bool = True,
    t_start: float = 1e-5,
    t_end: float = 7.0,
    init_theta: torch.Tensor | None = None,
    l2_prior: float = 1e-3,
    n_adam: int = 50,
    max_lbfgs: int = 12,
) -> torch.Tensor:
    th0 = (
        default_init_theta(device=device, dtype=dtype)
        if init_theta is None
        else init_theta.clone().detach().to(device=device, dtype=dtype)
    )
    theta = th0.clone().detach().requires_grad_(True)
    anchor = default_init_theta(device=device, dtype=dtype)

    total_n_const = sum(
        int(np.sum((s["t_days_np"] >= t_start) & (s["t_days_np"] < t_end)))
        for s in train_seqs
    )
    inv_n = 1.0 / max(total_n_const, 1)

    opt_adam = torch.optim.Adam([theta], lr=0.08)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adam, T_max=max(n_adam, 1), eta_min=0.01)
    for _ in range(n_adam):
        opt_adam.zero_grad()
        for s in train_seqs:
            r = eval_sequence_ll(s, theta, t_start, t_end, use_stai=use_stai)
            (-r["ll_total"] * inv_n).backward()
        (l2_prior * torch.sum((theta - anchor) ** 2)).backward()
        opt_adam.step()
        sched.step()

    if max_lbfgs > 0:
        opt_lbfgs = torch.optim.LBFGS(
            [theta], lr=0.7, max_iter=max_lbfgs, line_search_fn="strong_wolfe", tolerance_grad=1e-4
        )

        def closure():
            opt_lbfgs.zero_grad()
            tot_val = 0.0
            for s in train_seqs:
                r = eval_sequence_ll(s, theta, t_start, t_end, use_stai=use_stai)
                loss_s = -r["ll_total"] * inv_n
                loss_s.backward()
                tot_val += float(loss_s.item())
            reg = l2_prior * torch.sum((theta - anchor) ** 2)
            reg.backward()
            return torch.tensor(tot_val + float(reg.item()), device=device, dtype=dtype)

        opt_lbfgs.step(closure)
    return theta.detach()


def fit_b0_global_sigma(
    train_seqs: list[dict],
    theta_global: torch.Tensor,
    seed: int = 99,
) -> torch.Tensor:
    """Fit constant global posterior uncertainty vector sigma_global on R_train (B0_Marginalized)."""
    device = theta_global.device
    dtype = theta_global.dtype
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    exs = []
    for s in train_seqs:
        for (t_ctx, t_end) in [(0.25, 3.0), (1.0, 7.0)]:
            n_t = int(np.sum((s["t_days_np"] >= t_ctx) & (s["t_days_np"] < t_end)))
            exs.append({"seq": s, "region": s["region"], "t_ctx": t_ctx, "t_end": t_end, "n_tgt": n_t})

    reg_n: dict[str, int] = {}
    for e in exs:
        reg_n[e["region"]] = reg_n.get(e["region"], 0) + max(e["n_tgt"], 0)
    mean_n = float(np.mean(list(reg_n.values())))
    reg_w = {r: mean_n / max(float(n), 1.0) for r, n in reg_n.items()}

    raw_sig = torch.tensor(
        [-1.5, -2.0, -1.8, -1.8, -1.6, -2.0, -2.0, -2.2, -1.8, -2.0, -2.0, -2.5],
        device=device, dtype=dtype, requires_grad=True,
    )
    opt = torch.optim.Adam([raw_sig], lr=0.08)
    n_draws_tr = 8

    for _ in range(8):
        perm = rng.permutation(len(exs))
        for b0 in range(0, len(perm), 24):
            b_sub = perm[b0:b0 + 24]
            opt.zero_grad()
            denom = sum(reg_w[exs[int(k)]["region"]] * max(exs[int(k)]["n_tgt"], 1) for k in b_sub)
            inv_denom = 1.0 / max(denom, 1.0)
            for k in b_sub:
                ex = exs[int(k)]
                sig = 0.01 + 0.65 * torch.sigmoid(raw_sig)
                z_half = torch.randn((n_draws_tr // 2, 12), device=device, dtype=dtype)
                z_all = torch.cat([z_half, -z_half], dim=0)
                lls = []
                for d in range(n_draws_tr):
                    th_d = theta_global + torch.clamp(sig * z_all[d], -2.0, 2.0)
                    r = eval_sequence_ll(ex["seq"], th_d, ex["t_ctx"], ex["t_end"], use_stai=True)
                    lls.append(r["ll_total"])
                ll_pred = torch.logsumexp(torch.stack(lls), dim=0) - math.log(float(n_draws_tr))
                loss_k = (-ll_pred * reg_w[ex["region"]]) * inv_denom + 1e-3 * torch.mean(sig ** 2) / len(b_sub)
                loss_k.backward()
            torch.nn.utils.clip_grad_norm_([raw_sig], 2.0)
            opt.step()

    with torch.no_grad():
        return (0.01 + 0.65 * torch.sigmoid(raw_sig)).detach()


@torch.no_grad()
def eval_diag_predictive_ll(
    seq: dict,
    th_mean: torch.Tensor,
    sig_vec: torch.Tensor,
    t_start: float,
    t_end: float,
    n_draws: int = 16,
    seed: int = 123,
) -> dict:
    device = th_mean.device
    dtype = th_mean.dtype
    rng = np.random.default_rng(seed)
    half = n_draws // 2
    z_half = rng.standard_normal((half, 12))
    z = np.vstack([z_half, -z_half])

    lls_tot, lls_t, lls_s, lls_m, lam_list = [], [], [], [], []
    n_tgt = 0
    for k in range(n_draws):
        step = torch.clamp(sig_vec * torch.tensor(z[k], device=device, dtype=dtype), -2.2, 2.2)
        th_k = th_mean + step
        r = eval_sequence_ll(seq, th_k, t_start, t_end, use_stai=True)
        lls_tot.append(float(r["ll_total"].item()))
        lls_t.append(float(r["ll_time"].item()))
        lls_s.append(float(r["ll_space"].item()))
        lls_m.append(float(r["ll_mag"].item()))
        lam_list.append(float(r["lambda_obs"].item()))
        n_tgt = r["n_tgt"]

    return {
        "ll_total": _marginal_lse(lls_tot),
        "ll_time": _marginal_lse(lls_t),
        "ll_space": _marginal_lse(lls_s),
        "ll_mag": _marginal_lse(lls_m),
        "lambda_obs": float(np.mean(lam_list)),
        "n_tgt": n_tgt,
    }


def cap_covariance_marginal_sd(cov_sub: torch.Tensor, max_sd: float = 0.66) -> torch.Tensor:
    """Shrink Laplace covariance in a correlation-preserving way so no marginal SD exceeds max_sd."""
    cov_sym = 0.5 * (cov_sub + cov_sub.T)
    sd = torch.sqrt(torch.clamp(torch.diag(cov_sym), min=1e-12))
    scale = torch.clamp(float(max_sd) / sd, max=1.0)
    return cov_sym * (scale[:, None] * scale[None, :])


def fit_sequence_eb_map(
    seq: dict,
    theta_prior: torch.Tensor,
    prior_prec_diag: torch.Tensor,
    update_idx: list[int],
    t_ctx: float,
    use_stai: bool = True,
    compute_hessian: bool = False,
    max_iter: int = 16,
    tolerance_grad: float = 1e-4,
    delta_clip: float = 3.5,
    return_diagnostics: bool = False,
):
    device = theta_prior.device
    dtype = theta_prior.dtype
    sub_idx = torch.tensor(update_idx, dtype=torch.long, device=device)
    prec_sub = prior_prec_diag[sub_idx].to(device=device, dtype=dtype)
    delta_sub = torch.zeros(len(update_idx), device=device, dtype=dtype, requires_grad=True)

    def make_theta(d_sub):
        th = theta_prior.clone()
        th[sub_idx] = th[sub_idx] + d_sub
        return th

    opt = torch.optim.LBFGS(
        [delta_sub],
        lr=0.8,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=tolerance_grad,
        tolerance_change=1e-10 if tolerance_grad <= 1e-5 else 1e-9,
    )
    n_evals = [0]

    def closure():
        opt.zero_grad()
        n_evals[0] += 1
        th = make_theta(delta_sub)
        r = eval_sequence_ll(seq, th, 1e-5, t_ctx, use_stai=use_stai)
        nlp = -r["ll_total"] + 0.5 * torch.sum(prec_sub * (delta_sub ** 2))
        nlp.backward()
        return nlp

    opt.step(closure)
    raw_d = delta_sub.detach()
    delta_bound_hit = bool(torch.any(torch.abs(raw_d) >= (delta_clip - 1e-6)).item())
    d_opt = torch.clamp(raw_d, -delta_clip, delta_clip)
    th_map = make_theta(d_opt).detach()

    # Final gradient norm at d_opt
    dv_g = d_opt.clone().detach().requires_grad_(True)
    r_g = eval_sequence_ll(seq, make_theta(dv_g), 1e-5, t_ctx, use_stai=use_stai)
    nlp_g = -r_g["ll_total"] + 0.5 * torch.sum(prec_sub * (dv_g ** 2))
    g_final = torch.autograd.grad(nlp_g, dv_g)[0].detach()
    grad_norm = float(torch.linalg.norm(g_final.double()).item())

    cov_sub = None
    hess_floor_hit = False
    max_sd = 0.0
    if compute_hessian:
        D = len(update_idx)
        eps = 1e-3
        H = torch.zeros((D, D), device=device, dtype=torch.float64)

        def grad_nlp(dv):
            dv_r = dv.clone().detach().requires_grad_(True)
            th = make_theta(dv_r)
            r = eval_sequence_ll(seq, th, 1e-5, t_ctx, use_stai=use_stai)
            nlp = -r["ll_total"] + 0.5 * torch.sum(prec_sub * (dv_r ** 2))
            g = torch.autograd.grad(nlp, dv_r)[0]
            return g.detach().double()

        for j in range(D):
            ej = torch.zeros(D, device=device, dtype=dtype)
            ej[j] = eps
            gp = grad_nlp(d_opt + ej)
            gm = grad_nlp(d_opt - ej)
            H[:, j] = (gp - gm) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        try:
            evals, evecs = torch.linalg.eigh(H)
            min_ev = max(float(prec_sub.min().item()) * 0.25, 0.2)
            hess_floor_hit = bool(torch.any(evals < min_ev).item())
            evals_cl = torch.clamp(evals, min=min_ev)
            cov_sub = ((evecs * (1.0 / evals_cl)[None, :]) @ evecs.T).to(dtype=dtype)
            max_sd = float(torch.sqrt(torch.clamp(torch.diag(cov_sub), min=1e-12)).max().item())
        except Exception:
            hess_floor_hit = True
            cov_sub = torch.diag(1.0 / torch.clamp(prec_sub, min=0.5))
            max_sd = float(torch.sqrt(torch.clamp(torch.diag(cov_sub), min=1e-12)).max().item())

    if return_diagnostics:
        diag = {
            "grad_norm": grad_norm,
            "n_closure_evals": int(n_evals[0]),
            "delta_bound_hit": delta_bound_hit,
            "hess_floor_hit": hess_floor_hit,
            "max_sd": max_sd,
        }
        return th_map, cov_sub, diag
    return th_map, cov_sub


@torch.no_grad()
def eval_laplace_predictive_ll(
    seq: dict,
    theta_map: torch.Tensor,
    cov_sub: torch.Tensor,
    update_idx: list[int],
    t_start: float,
    t_end: float,
    use_stai: bool = True,
    n_draws: int = 16,
    seed: int = 123,
) -> dict:
    device = theta_map.device
    dtype = theta_map.dtype
    sub_idx = torch.tensor(update_idx, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)
    D = len(update_idx)
    half = n_draws // 2
    z_half = rng.standard_normal((half, D))
    z = np.vstack([z_half, -z_half])
    try:
        L = torch.linalg.cholesky(
            cov_sub.double() + 1e-6 * torch.eye(D, device=device, dtype=torch.float64)
        ).to(dtype=dtype)
    except Exception:
        L = torch.diag(torch.sqrt(torch.clamp(torch.diag(cov_sub), min=1e-6)))

    lls_tot, lls_t, lls_s, lls_m, lam_list = [], [], [], [], []
    n_tgt = 0
    for k in range(n_draws):
        step = torch.clamp(L @ torch.tensor(z[k], device=device, dtype=dtype), -2.5, 2.5)
        th_k = theta_map.clone()
        th_k[sub_idx] = th_k[sub_idx] + step
        r = eval_sequence_ll(seq, th_k, t_start, t_end, use_stai=use_stai)
        lls_tot.append(float(r["ll_total"].item()))
        lls_t.append(float(r["ll_time"].item()))
        lls_s.append(float(r["ll_space"].item()))
        lls_m.append(float(r["ll_mag"].item()))
        lam_list.append(float(r["lambda_obs"].item()))
        n_tgt = r["n_tgt"]

    return {
        "ll_total": _marginal_lse(lls_tot),
        "ll_time": _marginal_lse(lls_t),
        "ll_space": _marginal_lse(lls_s),
        "ll_mag": _marginal_lse(lls_m),
        "lambda_obs": float(np.mean(lam_list)),
        "n_tgt": n_tgt,
    }


def estimate_empirical_prior_prec(
    train_seqs: list[dict],
    theta_global: torch.Tensor,
    update_idx: list[int],
    t_ctx: float,
    t_end: float,
    use_stai: bool = True,
) -> tuple[torch.Tensor, float]:
    device = theta_global.device
    dtype = theta_global.dtype
    base_std = torch.tensor(
        [1.0, 0.7, 0.7, 1.0, 1.0, 0.7, 0.7, 0.8, 1.0, 0.8, 0.8, 0.35],
        device=device, dtype=dtype,
    )
    base_prec = 1.0 / (base_std ** 2)
    scales = [0.5, 1.5, 4.0, 10.0, 25.0]
    best_scale = 4.0
    best_score = -1e18

    active_tr = [
        s for s in train_seqs
        if int(np.sum((s["t_days_np"] >= t_ctx) & (s["t_days_np"] < t_end))) >= 3
    ]
    if len(active_tr) > 28:
        step = len(active_tr) / 28.0
        active_tr = [active_tr[int(i * step)] for i in range(28)]

    for sc in scales:
        prec = base_prec * sc
        tot_ll = 0.0
        tot_n = 0
        for s in active_tr:
            th_map, _ = fit_sequence_eb_map(
                s, theta_global, prec, update_idx, t_ctx,
                use_stai=use_stai, compute_hessian=False, max_iter=12,
            )
            with torch.no_grad():
                r = eval_sequence_ll(s, th_map, t_ctx, t_end, use_stai=use_stai)
            tot_ll += float(r["ll_total"].item())
            tot_n += r["n_tgt"]
        score = tot_ll / max(tot_n, 1)
        if score > best_score:
            best_score = score
            best_scale = sc

    return base_prec * best_scale, best_scale


@torch.no_grad()
def eval_eb11_predictive_ll(
    seq: dict,
    theta_map: torch.Tensor,
    cov_sub: torch.Tensor,
    update_idx: list[int],
    beta_sigma: float,
    t_start: float,
    t_end: float,
    use_stai: bool = True,
    n_draws: int = 16,
    seed: int = 123,
) -> dict:
    """Laplace predictive LL over 11 non-beta params + empirical marginalization over frozen beta."""
    device = theta_map.device
    dtype = theta_map.dtype
    sub_idx = torch.tensor(update_idx, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)
    D = len(update_idx)
    half = n_draws // 2
    z_half = rng.standard_normal((half, D))
    z = np.vstack([z_half, -z_half])
    zb_half = rng.standard_normal((half,))
    zb = np.concatenate([zb_half, -zb_half])
    try:
        L = torch.linalg.cholesky(
            cov_sub.double() + 1e-6 * torch.eye(D, device=device, dtype=torch.float64)
        ).to(dtype=dtype)
    except Exception:
        L = torch.diag(torch.sqrt(torch.clamp(torch.diag(cov_sub), min=1e-6)))

    lls_tot, lls_t, lls_s, lls_m, lam_list = [], [], [], [], []
    n_tgt = 0
    for k in range(n_draws):
        step = torch.clamp(L @ torch.tensor(z[k], device=device, dtype=dtype), -2.5, 2.5)
        th_k = theta_map.clone()
        th_k[sub_idx] = th_k[sub_idx] + step
        th_k[11] = th_k[11] + float(np.clip(zb[k] * beta_sigma, -2.2, 2.2))
        r = eval_sequence_ll(seq, th_k, t_start, t_end, use_stai=use_stai)
        lls_tot.append(float(r["ll_total"].item()))
        lls_t.append(float(r["ll_time"].item()))
        lls_s.append(float(r["ll_space"].item()))
        lls_m.append(float(r["ll_mag"].item()))
        lam_list.append(float(r["lambda_obs"].item()))
        n_tgt = r["n_tgt"]

    arr = np.asarray(lls_tot, dtype=np.float64)
    mx = float(np.max(arr))
    w_post = np.exp(arr - mx)
    w_post /= np.sum(w_post)
    return {
        "ll_total": _marginal_lse(lls_tot),
        "ll_time": _marginal_lse(lls_t),
        "ll_space": _marginal_lse(lls_s),
        "ll_mag": _marginal_lse(lls_m),
        "ll_time_wpost": float(np.sum(w_post * np.asarray(lls_t, dtype=np.float64))),
        "ll_space_wpost": float(np.sum(w_post * np.asarray(lls_s, dtype=np.float64))),
        "ll_mag_wpost": float(np.sum(w_post * np.asarray(lls_m, dtype=np.float64))),
        "lambda_obs": float(np.mean(lam_list)),
        "n_tgt": n_tgt,
    }


def estimate_eb11_empirical_prior_prec(
    train_seqs: list[dict],
    theta_global: torch.Tensor,
    sigma_global: torch.Tensor,
    t_ctx: float,
    t_end: float,
    use_stai: bool = True,
) -> tuple[torch.Tensor, float]:
    """Tune empirical-prior precision scale strictly on R_train via Laplace predictive LL.

    Uses per-parameter prior precision base = 1 / sigma_global^2 (from B0_Marginalized on R_train)
    and searches an interior-verified log-spaced grid [0.0078125 .. 64.0] over all 11 non-beta params.
    """
    base_prec = 1.0 / torch.clamp(sigma_global, min=0.05) ** 2
    beta_sig = float(sigma_global[11].item())
    scales = [0.0078125, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    best_scale = 1.0
    best_score = -1e18

    active_tr = [
        s for s in train_seqs
        if int(np.sum((s["t_days_np"] >= t_ctx) & (s["t_days_np"] < t_end))) >= 3
    ]
    if len(active_tr) > 28:
        step = len(active_tr) / 28.0
        active_tr = [active_tr[int(i * step)] for i in range(28)]

    for sc in scales:
        prec = base_prec * sc
        tot_ll = 0.0
        tot_n = 0
        for s in active_tr:
            th_map, cov_sub = fit_sequence_eb_map(
                s, theta_global, prec, IDX_EB11, t_ctx,
                use_stai=use_stai, compute_hessian=True, max_iter=24,
            )
            r = eval_eb11_predictive_ll(
                s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end,
                use_stai=use_stai, n_draws=16, seed=123,
            )
            tot_ll += float(r["ll_total"])
            tot_n += r["n_tgt"]
        score = tot_ll / max(tot_n, 1)
        if score > best_score:
            best_score = score
            best_scale = sc

    return base_prec * best_scale, best_scale


def estimate_eb11_empirical_prior_prec_full(
    train_seqs: list[dict],
    theta_global: torch.Tensor,
    sigma_global: torch.Tensor,
    t_ctx: float,
    t_end: float,
    use_stai: bool = True,
    max_iter: int = 200,
    tolerance_grad: float = 1e-6,
    delta_clip: float = 6.0,
) -> tuple[torch.Tensor, float]:
    """Tune empirical-prior precision scale on ALL R_train sequences with region-balanced weighting.

    Converged L-BFGS (max_iter>=200, tolerance_grad=1e-6, wide delta_clip=6.0) over the 14-point
    interior log-spaced grid [0.0078125 .. 64.0], averaging per-region pooled LL equally across
    all training regions (matching QuakeZero's region-balanced objective).
    """
    base_prec = 1.0 / torch.clamp(sigma_global, min=0.05) ** 2
    beta_sig = float(sigma_global[11].item())
    scales = [0.0078125, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    best_scale = 1.0
    best_score = -1e18

    by_reg: dict[str, list[dict]] = {}
    for s in train_seqs:
        by_reg.setdefault(s["region"], []).append(s)

    for sc in scales:
        prec = base_prec * sc
        reg_scores = []
        for r_name, r_seqs in sorted(by_reg.items()):
            tot_ll = 0.0
            tot_n = 0
            for s in r_seqs:
                th_map, cov_sub = fit_sequence_eb_map(
                    s, theta_global, prec, IDX_EB11, t_ctx,
                    use_stai=use_stai, compute_hessian=True,
                    max_iter=max_iter, tolerance_grad=tolerance_grad, delta_clip=delta_clip,
                )
                res = eval_eb11_predictive_ll(
                    s, th_map, cov_sub, IDX_EB11, beta_sig, t_ctx, t_end,
                    use_stai=use_stai, n_draws=16, seed=123,
                )
                tot_ll += res["ll_total"]
                tot_n += res["n_tgt"]
            if tot_n > 0:
                reg_scores.append(tot_ll / float(tot_n))
        score = float(np.mean(reg_scores)) if reg_scores else -1e18
        if score > best_score:
            best_score = score
            best_scale = sc

    return base_prec * best_scale, best_scale


def summarize_metrics(records: list[dict]) -> dict:
    tot_ll = sum(r["ll_total"] for r in records)
    tot_t = sum(r["ll_time"] for r in records)
    tot_s = sum(r["ll_space"] for r in records)
    tot_m = sum(r["ll_mag"] for r in records)
    tot_n = sum(r["n_tgt"] for r in records)
    tot_lam = sum(r["lambda_obs"] for r in records)

    by_r: dict[str, list[dict]] = {}
    for r in records:
        by_r.setdefault(r["region"], []).append(r)

    per_region = {}
    for reg, lst in sorted(by_r.items()):
        rn = sum(x["n_tgt"] for x in lst)
        rll = sum(x["ll_total"] for x in lst)
        rt = sum(x["ll_time"] for x in lst)
        rs = sum(x["ll_space"] for x in lst)
        rm = sum(x["ll_mag"] for x in lst)
        rlam = sum(x["lambda_obs"] for x in lst)
        per_region[reg] = {
            "n_seqs": len(lst),
            "n_tgt": rn,
            "ll_per_ev": rll / max(rn, 1),
            "ll_time_per_ev": rt / max(rn, 1),
            "ll_space_per_ev": rs / max(rn, 1),
            "ll_mag_per_ev": rm / max(rn, 1),
            "lambda_over_n": rlam / max(rn, 1),
        }

    eq_reg_ll = float(np.mean([v["ll_per_ev"] for v in per_region.values()]))
    return {
        "n_seqs": len(records),
        "n_tgt": tot_n,
        "pooled_ll_per_ev": tot_ll / max(tot_n, 1),
        "pooled_ll_time": tot_t / max(tot_n, 1),
        "pooled_ll_space": tot_s / max(tot_n, 1),
        "pooled_ll_mag": tot_m / max(tot_n, 1),
        "equal_region_ll_per_ev": eq_reg_ll,
        "lambda_over_n": tot_lam / max(tot_n, 1),
        "per_region": per_region,
    }


def run_integrity_checks(seqs: list[dict], manifest_path, device: torch.device, dtype: torch.dtype) -> dict:
    """Verify exact compensator (<1e-4), 2D spatial integral (<1e-4), 0 overlaps, and NumPy/Torch parity."""
    import json
    from pathlib import Path

    theta_test = default_init_theta(device=device, dtype=dtype)
    f2b_test = {
        "ct": torch.tensor(math.cos(0.7), device=device, dtype=dtype),
        "st": torch.tensor(math.sin(0.7), device=device, dtype=dtype),
        "inv_sx": torch.tensor(1.0 / 1.6, device=device, dtype=dtype),
        "inv_sy": torch.tensor(1.6, device=device, dtype=dtype),
        "pi_tip": torch.tensor(0.25, device=device, dtype=dtype),
        "L0": torch.tensor(0.4, device=device, dtype=dtype),
        "gamma_L": torch.tensor(0.7, device=device, dtype=dtype),
        "d_tip_scale": torch.tensor(0.8, device=device, dtype=dtype),
        "w_pos": torch.tensor(0.72, device=device, dtype=dtype),
    }

    th64 = default_init_theta(device="cpu", dtype=torch.float64)
    p_tc = unpack_theta(th64, use_stai=True)
    p_np = unpack_theta_np(th64.numpy(), use_stai=True)
    max_unpack_diff = max(abs(float(p_tc[k].item()) - float(p_np[k])) for k in p_np)
    s_tc, w_tc = build_tapered_omori_poles(p_tc["p"], p_tc["c"], p_tc["tau"])
    s_np, w_np = build_tapered_omori_poles_np(p_np["p"], p_np["c"], p_np["tau"])
    max_pole_diff = max(
        float(np.max(np.abs(s_tc.numpy() - s_np) / np.maximum(np.abs(s_tc.numpy()), 1.0))),
        float(np.max(np.abs(w_tc.numpy() - w_np) / np.maximum(np.abs(w_tc.numpy()), 1.0))),
    )
    parity_ok = (max_unpack_diff < 1e-12) and (max_pole_diff < 1e-12)

    by_r: dict[str, list[dict]] = {}
    for s in seqs:
        by_r.setdefault(s["region"], []).append(s)
    sample_seqs = []
    for _, lst in sorted(by_r.items()):
        lst_sorted = sorted(lst, key=lambda x: -int(np.sum((x["t_days_np"] >= 0.25) & (x["t_days_np"] < 3.0))))
        sample_seqs.extend(lst_sorted[:2])

    max_lam_err = 0.0
    max_sp_err = 0.0
    n_checks = 0
    for s in sample_seqs:
        for use_stai, f2b in [(True, None), (False, None), (True, f2b_test)]:
            c = verify_compensator_and_spatial_integral(s, theta_test, 0.25, 3.0, use_stai=use_stai, f2b_params=f2b)
            max_lam_err = max(max_lam_err, abs(c["lambda_ratio"] - 1.0))
            max_sp_err = max(max_sp_err, abs(c["spatial_2d_integral"] - 1.0))
            n_checks += 1

    manifest = json.loads(Path(manifest_path).read_text())
    m_seqs = manifest["sequences"]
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

    all_pass = (max_lam_err < 1e-4) and (max_sp_err < 1e-4) and (n_overlap == 0) and parity_ok
    return {
        "max_lambda_err": max_lam_err,
        "max_spatial_err": max_sp_err,
        "max_unpack_diff": max_unpack_diff,
        "max_pole_diff": max_pole_diff,
        "n_overlaps": n_overlap,
        "n_regions": len(by_r),
        "n_sequences": len(seqs),
        "n_checks": n_checks,
        "pass": all_pass,
        "device": str(device),
        "dtype": str(dtype),
    }
