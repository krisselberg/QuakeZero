"""Equal-protocol RECAST-style Neural Spatio-Temporal Point Process (NeuralTPP_RECAST).

Implements a parameter-matched recurrent neural point process inspired by RECAST
(Dascher-Cousineau et al., GRL 2023; Shchur et al., ICLR 2020) for time, extended
with an author-constructed 4-anchor heavy-tailed spatial mixture head and a STAI-capable
magnitude head for joint (time, space, magnitude) forecasting on matched sequence windows:
  - Causal GRU event-history encoder over region-agnostic, train-split standardized event features.
  - Closed-form K-component Log-Normal Mixture inter-event temporal density & survival function
    with left-censoring at t_start and right-censoring at t_end (matching nats/event units to ETAS).
  - Normalized 4-component heavy-tailed 2D spatial mixture combining the causal
    pre-mainshock KDE p_bg(x) with neural 2D Lomax kernels around the mainshock, the most
    recent event, and the exponentially weighted causal recent centroid.
  - Normalized STAI-capable Gutenberg-Richter magnitude density.
  - Vectorized autoregressive generative CSEP simulator (zero-drop N/S/M/L tests).
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quakezero.etas_core import SM_MAG_EDGES, evaluate_csep_from_sims

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
EVENT_FEAT_DIM = 10


def build_causal_event_tensors(
    seq: dict,
    t_end: float,
    device: torch.device,
    dtype: torch.dtype,
    max_hist_events: int = 100000,
) -> dict:
    """Build strictly causal per-event input features and spatial anchors for t in [-30d, t_end)."""
    t_all = seq["t_days_np"]
    xy_all = seq["xy_km_np"]
    dm_all = seq["dm_np"]
    p_bg_all = seq["p_bg_np"]
    R_seq = float(seq["radius_km"])
    log_mu_pre = math.log(max(float(seq["mu_pre_day"]), 1e-4))
    main_dm = float(seq["main_dm"])
    log_depth = math.log1p(max(float(seq["main_depth_km"]), 0.0))

    mask = (t_all >= -30.0) & (t_all < t_end)
    t_h = t_all[mask]
    xy_h = xy_all[mask]
    dm_h = dm_all[mask]
    p_bg_h = p_bg_all[mask]

    if len(t_h) > max_hist_events:
        # Keep strictly the most recent max_hist_events up to t_end (never drops target events unless >1024)
        t_h = t_h[-max_hist_events:]
        xy_h = xy_h[-max_hist_events:]
        dm_h = dm_h[-max_hist_events:]
        p_bg_h = p_bg_h[-max_hist_events:]

    N = len(t_h)
    if N == 0:
        return {
            "n_events": 0,
            "t_h_np": t_h,
            "xy_h_np": xy_h,
            "dm_h_np": dm_h,
            "feats": torch.zeros((0, EVENT_FEAT_DIM), device=device, dtype=dtype),
            "xy_h": torch.zeros((0, 2), device=device, dtype=dtype),
            "dm_h": torch.zeros((0,), device=device, dtype=dtype),
            "p_bg_h": torch.zeros((0,), device=device, dtype=dtype),
            "cent_after": torch.zeros((0, 2), device=device, dtype=dtype),
            "static_ctx": torch.tensor([log_mu_pre, main_dm, log_depth], device=device, dtype=dtype),
        }

    dt_prev = np.empty(N, dtype=np.float64)
    dt_prev[0] = max(t_h[0] - (-30.0), 1e-5)
    if N > 1:
        dt_prev[1:] = np.maximum(t_h[1:] - t_h[:-1], 1e-7)

    # Exponentially weighted causal recent centroid (after each event i)
    cent_after = np.zeros((N, 2), dtype=np.float64)
    w_sum = 0.0
    wx = np.zeros(2, dtype=np.float64)
    for i in range(N):
        if i > 0:
            dec = math.exp(-0.5 * max(t_h[i] - t_h[i - 1], 0.0))
            w_sum *= dec
            wx *= dec
        wi = math.exp(min(0.8 * dm_h[i], 5.0))
        w_sum += wi
        wx += wi * xy_h[i]
        cent_after[i] = wx / max(w_sum, 1e-8)

    r_norm = np.hypot(xy_h[:, 0], xy_h[:, 1]) / max(R_seq, 1.0)
    feats_np = np.column_stack([
        np.log(np.maximum(dt_prev, 1e-7)),
        dm_h,
        xy_h[:, 0] / max(R_seq, 1.0),
        xy_h[:, 1] / max(R_seq, 1.0),
        r_norm,
        np.arcsinh(t_h),
        (t_h >= 0.0).astype(np.float64),
        np.full(N, log_mu_pre),
        np.full(N, main_dm),
        np.full(N, log_depth),
    ])

    return {
        "n_events": N,
        "t_h_np": t_h,
        "xy_h_np": xy_h,
        "dm_h_np": dm_h,
        "feats": torch.tensor(feats_np, device=device, dtype=dtype),
        "xy_h": torch.tensor(xy_h, device=device, dtype=dtype),
        "dm_h": torch.tensor(dm_h, device=device, dtype=dtype),
        "p_bg_h": torch.tensor(p_bg_h, device=device, dtype=dtype),
        "cent_after": torch.tensor(cent_after, device=device, dtype=dtype),
        "static_ctx": torch.tensor([log_mu_pre, main_dm, log_depth], device=device, dtype=dtype),
    }


class TrainSplitStandardizer(nn.Module):
    """Per-feature standardization fit strictly on R_train (zero cross-feature distortion)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))

    def set_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.feat_mean.copy_(mu.to(device=self.feat_mean.device, dtype=self.feat_mean.dtype))
        self.feat_std.copy_(torch.clamp(sd, min=1e-4).to(device=self.feat_std.device, dtype=self.feat_std.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.feat_mean) / self.feat_std, -8.0, 8.0)


class NeuralSTPP_RECAST(nn.Module):
    """Parameter-matched RECAST-style Neural Spatio-Temporal Marked Point Process."""

    def __init__(
        self,
        in_dim: int = EVENT_FEAT_DIM,
        hidden_dim: int = 64,
        n_time_mix: int = 16,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_time_mix = n_time_mix

        self.in_norm = TrainSplitStandardizer(in_dim)
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.init_h_net = nn.Linear(3, hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Temporal Log-Normal Mixture head (RECAST / Shchur et al. 2020)
        self.time_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3 * n_time_mix),
        )
        # Initialize mixture centers spanning log(1e-4 days) .. log(20 days)
        with torch.no_grad():
            self.time_head[-1].weight.mul_(0.1)
            b = torch.zeros(3 * n_time_mix)
            b[n_time_mix:2 * n_time_mix] = torch.linspace(-8.0, 2.5, n_time_mix)
            b[2 * n_time_mix:] = 0.0
            self.time_head[-1].bias.copy_(b)

        # Spatial 4-component mixture head: [bg_kde, mainshock, last_event, causal_centroid]
        # Outputs: 4 logits + 3 log-scales (d_main, d_last, d_cent) + 1 raw_rho + 2 centroid offset
        self.space_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 10),
        )
        with torch.no_grad():
            self.space_head[-1].weight.mul_(0.1)
            self.space_head[-1].bias.copy_(
                torch.tensor([-0.5, 0.5, 0.2, 0.2, 1.5, 0.5, 1.0, -0.5, 0.0, 0.0])
            )

        # Magnitude head: STAI-capable Gutenberg-Richter [log_beta, raw_eta, raw_gamma]
        self.mag_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 3),
        )
        with torch.no_grad():
            self.mag_head[-1].weight.mul_(0.1)
            self.mag_head[-1].bias.copy_(torch.tensor([math.log(2.3026), -1.8, 0.0]))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def decode_time_params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.time_head(self.drop(h))
        K = self.n_time_mix
        log_pi = F.log_softmax(raw[..., :K], dim=-1)
        mu = torch.clamp(raw[..., K:2 * K], -14.0, 6.0)
        sigma = 0.15 + 2.85 * torch.sigmoid(raw[..., 2 * K:])
        return log_pi, mu, sigma

    def log_time_pdf_and_surv(
        self,
        tau: torch.Tensor,
        log_pi: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tau_c = torch.clamp(tau, min=1e-7)
        log_tau = torch.log(tau_c).unsqueeze(-1)
        z = (log_tau - mu) / sigma
        log_f_k = log_pi - log_tau - torch.log(sigma) - LOG_SQRT_2PI - 0.5 * (z * z)
        log_f = torch.logsumexp(log_f_k, dim=-1)
        log_s_k = log_pi + torch.special.log_ndtr(-z)
        log_s = torch.logsumexp(log_s_k, dim=-1)
        return log_f, log_s

    def log_time_surv(
        self,
        tau: torch.Tensor,
        log_pi: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        tau_c = torch.clamp(tau, min=1e-7)
        log_tau = torch.log(tau_c).unsqueeze(-1)
        z = (log_tau - mu) / sigma
        log_s_k = log_pi + torch.special.log_ndtr(-z)
        return torch.logsumexp(log_s_k, dim=-1)

    def decode_space_params(self, h: torch.Tensor) -> dict:
        raw = self.space_head(self.drop(h))
        log_w = F.log_softmax(raw[..., :4], dim=-1)
        d_main = torch.exp(torch.clamp(raw[..., 4], math.log(0.1), math.log(2000.0)))
        d_last = torch.exp(torch.clamp(raw[..., 5], math.log(0.05), math.log(1000.0)))
        d_cent = torch.exp(torch.clamp(raw[..., 6], math.log(0.1), math.log(2000.0)))
        rho = 0.35 + 2.65 * torch.sigmoid(raw[..., 7])
        off_cent = 10.0 * torch.tanh(raw[..., 8:10])
        return {
            "log_w": log_w,
            "d_main": d_main,
            "d_last": d_last,
            "d_cent": d_cent,
            "rho": rho,
            "off_cent": off_cent,
        }

    def log_space_pdf(
        self,
        xy: torch.Tensor,
        p_bg: torch.Tensor,
        last_xy: torch.Tensor,
        cent_xy: torch.Tensor,
        sp: dict,
    ) -> torch.Tensor:
        rho = sp["rho"]
        log_c = torch.log(rho / math.pi)

        def log_lomax(diff: torch.Tensor, d_sc: torch.Tensor) -> torch.Tensor:
            r2 = torch.sum(diff * diff, dim=-1)
            return log_c - torch.log(d_sc) - (1.0 + rho) * torch.log1p(r2 / d_sc)

        lp_bg = torch.log(torch.clamp(p_bg, min=1e-30))
        lp_main = log_lomax(xy, sp["d_main"])
        lp_last = log_lomax(xy - last_xy, sp["d_last"])
        lp_cent = log_lomax(xy - (cent_xy + sp["off_cent"]), sp["d_cent"])

        comp = torch.stack([lp_bg, lp_main, lp_last, lp_cent], dim=-1) + sp["log_w"]
        return torch.logsumexp(comp, dim=-1)

    def decode_mag_params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.mag_head(self.drop(h))
        beta = torch.exp(torch.clamp(raw[..., 0], math.log(1.0), math.log(4.5)))
        eta = 0.90 * torch.sigmoid(raw[..., 1])
        gamma = 0.3 + 5.0 * torch.sigmoid(raw[..., 2])
        return beta, eta, gamma

    def log_mag_pdf(
        self,
        dm: torch.Tensor,
        beta: torch.Tensor,
        eta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        Z = torch.clamp(1.0 - eta * (beta / (beta + gamma)), min=1e-5)
        q = torch.clamp(1.0 - eta * torch.exp(-gamma * dm), min=1e-6)
        return torch.log(beta) - beta * dm + torch.log(q) - torch.log(Z)

    def eval_sequence_ll(
        self,
        seq: dict,
        t_start: float,
        t_end: float,
        cache: Optional[dict] = None,
    ) -> dict:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if cache is None:
            cache = build_causal_event_tensors(seq, t_end, device=device, dtype=dtype)

        N = cache["n_events"]
        h0 = torch.tanh(self.init_h_net(cache["static_ctx"])).view(1, 1, self.hidden_dim)

        if N > 0:
            x_in = self.in_norm(cache["feats"]).unsqueeze(0)
            h_seq, _ = self.gru(x_in, h0)
            h_after = h_seq.squeeze(0)  # (N, H)
        else:
            h_after = torch.zeros((0, self.hidden_dim), device=device, dtype=dtype)

        t_h_np = cache["t_h_np"]
        pre_idx = np.where(t_h_np < t_start)[0]
        tgt_idx = np.where((t_h_np >= t_start) & (t_h_np < t_end))[0]
        n_tgt = int(len(tgt_idx))

        if len(pre_idx) > 0:
            last_pre = int(pre_idx[-1])
            t_prev = float(t_h_np[last_pre])
            h_prev = h_after[last_pre]
            xy_prev = cache["xy_h"][last_pre]
            cent_prev = cache["cent_after"][last_pre]
            tau_left = max(t_start - t_prev, 1e-7)
        else:
            t_prev = float(t_start)
            h_prev = h0.view(self.hidden_dim)
            xy_prev = torch.zeros(2, device=device, dtype=dtype)
            cent_prev = torch.zeros(2, device=device, dtype=dtype)
            tau_left = 0.0

        if n_tgt == 0:
            lp_0, mu_0, sg_0 = self.decode_time_params(h_prev.unsqueeze(0))
            tau_e = torch.tensor([max(t_end - t_prev, 1e-7)], device=device, dtype=dtype)
            log_s_end = self.log_time_surv(tau_e, lp_0, mu_0, sg_0)[0]
            if tau_left > 0.0:
                tau_l = torch.tensor([tau_left], device=device, dtype=dtype)
                log_s_left = self.log_time_surv(tau_l, lp_0, mu_0, sg_0)[0]
            else:
                log_s_left = torch.tensor(0.0, device=device, dtype=dtype)
            ll_time = log_s_end - log_s_left
            lam_obs = torch.clamp(-ll_time, min=0.0)
            return {
                "ll_total": ll_time,
                "ll_time": ll_time,
                "ll_space": torch.tensor(0.0, device=device, dtype=dtype),
                "ll_mag": torch.tensor(0.0, device=device, dtype=dtype),
                "lambda_obs": lam_obs,
                "n_tgt": 0,
            }

        # Hidden states immediately BEFORE each target event (strictly causal!)
        tgt_idx_t = torch.tensor(tgt_idx, device=device, dtype=torch.long)
        if n_tgt == 1:
            h_before = h_prev.unsqueeze(0)
            last_xy_before = xy_prev.unsqueeze(0)
            cent_before = cent_prev.unsqueeze(0)
            taus_np = np.array([max(float(t_h_np[tgt_idx[0]]) - t_prev, 1e-7)], dtype=np.float64)
        else:
            prev_tgt_idx = tgt_idx_t[:-1]
            h_before = torch.cat([h_prev.unsqueeze(0), h_after[prev_tgt_idx]], dim=0)
            last_xy_before = torch.cat([xy_prev.unsqueeze(0), cache["xy_h"][prev_tgt_idx]], dim=0)
            cent_before = torch.cat([cent_prev.unsqueeze(0), cache["cent_after"][prev_tgt_idx]], dim=0)
            t_tgt_np = t_h_np[tgt_idx]
            taus_np = np.empty(n_tgt, dtype=np.float64)
            taus_np[0] = max(float(t_tgt_np[0]) - t_prev, 1e-7)
            taus_np[1:] = np.maximum(t_tgt_np[1:] - t_tgt_np[:-1], 1e-7)

        taus = torch.tensor(taus_np, device=device, dtype=dtype)
        lp_t, mu_t, sg_t = self.decode_time_params(h_before)
        log_f_all, log_s_all = self.log_time_pdf_and_surv(taus, lp_t, mu_t, sg_t)

        # Left-censoring adjustment for first event if t_prev < t_start
        if tau_left > 0.0:
            tau_l_t = torch.tensor([tau_left], device=device, dtype=dtype)
            log_s_left = self.log_time_surv(tau_l_t, lp_t[0:1], mu_t[0:1], sg_t[0:1])[0]
        else:
            log_s_left = torch.tensor(0.0, device=device, dtype=dtype)

        # Right-censoring survival from last target event to t_end
        h_last = h_after[tgt_idx_t[-1]].unsqueeze(0)
        lp_end, mu_end, sg_end = self.decode_time_params(h_last)
        tau_end_t = torch.tensor([max(t_end - float(t_h_np[tgt_idx[-1]]), 1e-7)], device=device, dtype=dtype)
        log_s_end = self.log_time_surv(tau_end_t, lp_end, mu_end, sg_end)[0]

        ll_time = torch.sum(log_f_all) - log_s_left + log_s_end
        # Exact integrated intensity (compensator) = sum(-log S(tau_i)) + log S(tau_left) - log S(tau_end)
        lam_obs = torch.clamp(-torch.sum(log_s_all) + log_s_left - log_s_end, min=0.0)

        # Spatial LL
        sp = self.decode_space_params(h_before)
        ll_space = torch.sum(
            self.log_space_pdf(
                cache["xy_h"][tgt_idx_t],
                cache["p_bg_h"][tgt_idx_t],
                last_xy_before,
                cent_before,
                sp,
            )
        )

        # Magnitude LL
        beta, eta, gamma = self.decode_mag_params(h_before)
        ll_mag = torch.sum(self.log_mag_pdf(cache["dm_h"][tgt_idx_t], beta, eta, gamma))

        ll_total = ll_time + ll_space + ll_mag
        return {
            "ll_total": ll_total,
            "ll_time": ll_time,
            "ll_space": ll_space,
            "ll_mag": ll_mag,
            "lambda_obs": lam_obs,
            "n_tgt": n_tgt,
        }


class BranchingSpatialNeuralTPP(NeuralSTPP_RECAST):
    """RECAST-style Neural STPP upgraded with a full historical branching Lomax spatial head.

    Replaces the 3-anchor spatial shortcut with a learned-weight mixture of Lomax kernels
    summed over ALL strictly causal past events j < i plus the pre-mainshock KDE background:
      p(x_i | H_{t_i}) = w_bg(h_i) p_bg(x_i)
                       + (1 - w_bg(h_i)) sum_{j < i} pi_{ij} K_Lomax(||x_i - x_j||^2; d_{ij}, rho_i)
    where log pi_{ij} ~ u_parent(h_j) + alpha_sp(h_i) * dm_j - p_sp(h_i) * log(t_i - t_j + c_sp(h_i)).
    """

    def __init__(
        self,
        in_dim: int = EVENT_FEAT_DIM,
        hidden_dim: int = 64,
        n_time_mix: int = 16,
        dropout: float = 0.10,
    ):
        super().__init__(in_dim=in_dim, hidden_dim=hidden_dim, n_time_mix=n_time_mix, dropout=dropout)
        self.space_head = nn.Identity()
        self.parent_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        with torch.no_grad():
            self.parent_head[-1].weight.mul_(0.1)
            self.parent_head[-1].bias.copy_(torch.tensor([0.0, 0.5]))

        self.branch_space_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),
        )
        with torch.no_grad():
            self.branch_space_head[-1].weight.mul_(0.1)
            self.branch_space_head[-1].bias.copy_(
                torch.tensor([-2.0, 0.0, -0.3, -2.0, -0.4, -0.5])
            )

    def decode_parent_params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.parent_head(self.drop(h))
        u_p = torch.clamp(raw[..., 0], -6.0, 6.0)
        log_d0 = torch.clamp(raw[..., 1], math.log(0.05), math.log(500.0))
        return u_p, log_d0

    def decode_branch_space_params(self, h: torch.Tensor) -> dict:
        raw = self.branch_space_head(self.drop(h))
        w_bg = 0.005 + 0.990 * torch.sigmoid(raw[..., 0])
        alpha_sp = 4.0 * torch.sigmoid(raw[..., 1])
        p_sp = 0.4 + 2.1 * torch.sigmoid(raw[..., 2])
        c_sp = torch.exp(torch.clamp(raw[..., 3], math.log(1e-4), math.log(0.5)))
        gamma_sp = 2.0 * torch.sigmoid(raw[..., 4])
        rho = 0.35 + 2.65 * torch.sigmoid(raw[..., 5])
        return {
            "w_bg": w_bg,
            "alpha_sp": alpha_sp,
            "p_sp": p_sp,
            "c_sp": c_sp,
            "gamma_sp": gamma_sp,
            "rho": rho,
        }

    def eval_sequence_ll(
        self,
        seq: dict,
        t_start: float,
        t_end: float,
        cache: Optional[dict] = None,
    ) -> dict:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if cache is None:
            cache = build_causal_event_tensors(seq, t_end, device=device, dtype=dtype)

        N = cache["n_events"]
        h0 = torch.tanh(self.init_h_net(cache["static_ctx"])).view(1, 1, self.hidden_dim)

        if N > 0:
            x_in = self.in_norm(cache["feats"]).unsqueeze(0)
            h_seq, _ = self.gru(x_in, h0)
            h_after = h_seq.squeeze(0)
        else:
            h_after = torch.zeros((0, self.hidden_dim), device=device, dtype=dtype)

        t_h_np = cache["t_h_np"]
        pre_idx = np.where(t_h_np < t_start)[0]
        tgt_idx = np.where((t_h_np >= t_start) & (t_h_np < t_end))[0]
        n_tgt = int(len(tgt_idx))

        if len(pre_idx) > 0:
            last_pre = int(pre_idx[-1])
            t_prev = float(t_h_np[last_pre])
            h_prev = h_after[last_pre]
            tau_left = max(t_start - t_prev, 1e-7)
        else:
            t_prev = float(t_start)
            h_prev = h0.view(self.hidden_dim)
            tau_left = 0.0

        if n_tgt == 0:
            lp_0, mu_0, sg_0 = self.decode_time_params(h_prev.unsqueeze(0))
            tau_e = torch.tensor([max(t_end - t_prev, 1e-7)], device=device, dtype=dtype)
            log_s_end = self.log_time_surv(tau_e, lp_0, mu_0, sg_0)[0]
            if tau_left > 0.0:
                tau_l = torch.tensor([tau_left], device=device, dtype=dtype)
                log_s_left = self.log_time_surv(tau_l, lp_0, mu_0, sg_0)[0]
            else:
                log_s_left = torch.tensor(0.0, device=device, dtype=dtype)
            ll_time = log_s_end - log_s_left
            lam_obs = torch.clamp(-ll_time, min=0.0)
            return {
                "ll_total": ll_time,
                "ll_time": ll_time,
                "ll_space": torch.tensor(0.0, device=device, dtype=dtype),
                "ll_mag": torch.tensor(0.0, device=device, dtype=dtype),
                "lambda_obs": lam_obs,
                "n_tgt": 0,
            }

        tgt_idx_t = torch.tensor(tgt_idx, device=device, dtype=torch.long)
        if n_tgt == 1:
            h_before = h_prev.unsqueeze(0)
            taus_np = np.array([max(float(t_h_np[tgt_idx[0]]) - t_prev, 1e-7)], dtype=np.float64)
        else:
            prev_tgt_idx = tgt_idx_t[:-1]
            h_before = torch.cat([h_prev.unsqueeze(0), h_after[prev_tgt_idx]], dim=0)
            t_tgt_np = t_h_np[tgt_idx]
            taus_np = np.empty(n_tgt, dtype=np.float64)
            taus_np[0] = max(float(t_tgt_np[0]) - t_prev, 1e-7)
            taus_np[1:] = np.maximum(t_tgt_np[1:] - t_tgt_np[:-1], 1e-7)

        taus = torch.tensor(taus_np, device=device, dtype=dtype)
        lp_t, mu_t, sg_t = self.decode_time_params(h_before)
        log_f_all, log_s_all = self.log_time_pdf_and_surv(taus, lp_t, mu_t, sg_t)

        if tau_left > 0.0:
            tau_l_t = torch.tensor([tau_left], device=device, dtype=dtype)
            log_s_left = self.log_time_surv(tau_l_t, lp_t[0:1], mu_t[0:1], sg_t[0:1])[0]
        else:
            log_s_left = torch.tensor(0.0, device=device, dtype=dtype)

        h_last = h_after[tgt_idx_t[-1]].unsqueeze(0)
        lp_end, mu_end, sg_end = self.decode_time_params(h_last)
        tau_end_t = torch.tensor([max(t_end - float(t_h_np[tgt_idx[-1]]), 1e-7)], device=device, dtype=dtype)
        log_s_end = self.log_time_surv(tau_end_t, lp_end, mu_end, sg_end)[0]

        ll_time = torch.sum(log_f_all) - log_s_left + log_s_end
        lam_obs = torch.clamp(-torch.sum(log_s_all) + log_s_left - log_s_end, min=0.0)

        u_par_all, log_d0_all = self.decode_parent_params(h_after)
        bsp = self.decode_branch_space_params(h_before)

        t_all_t = torch.tensor(t_h_np, device=device, dtype=dtype)
        xy_all = cache["xy_h"]
        dm_all = cache["dm_h"]
        p_bg_tgt = cache["p_bg_h"][tgt_idx_t]
        lp_bg = torch.log(torch.clamp(p_bg_tgt, min=1e-30))

        all_j = torch.arange(N, device=device).unsqueeze(0)
        chunk_sz = 256
        lp_sp_chunks = []
        for c0 in range(0, n_tgt, chunk_sz):
            c1 = min(c0 + chunk_sz, n_tgt)
            idx_c = tgt_idx_t[c0:c1]
            valid_mask = all_j < idx_c.unsqueeze(1)
            has_parent = valid_mask.any(dim=1)

            dt_mat = torch.clamp(t_all_t[idx_c].unsqueeze(1) - t_all_t.unsqueeze(0), min=1e-7)
            diff_xy = xy_all[idx_c].unsqueeze(1) - xy_all.unsqueeze(0)
            r2_mat = torch.sum(diff_xy * diff_xy, dim=-1)

            alpha_c = bsp["alpha_sp"][c0:c1].unsqueeze(1)
            p_c = bsp["p_sp"][c0:c1].unsqueeze(1)
            c_c = bsp["c_sp"][c0:c1].unsqueeze(1)
            gam_c = bsp["gamma_sp"][c0:c1].unsqueeze(1)
            rho_c = bsp["rho"][c0:c1].unsqueeze(1)
            w_bg_c = bsp["w_bg"][c0:c1]

            logits_p = (
                u_par_all.unsqueeze(0)
                + alpha_c * dm_all.unsqueeze(0)
                - p_c * torch.log(dt_mat + c_c)
            )
            logits_p = logits_p.masked_fill(~valid_mask, -1e9)
            log_pi = F.log_softmax(logits_p, dim=-1)

            log_d_ij = torch.clamp(log_d0_all.unsqueeze(0) + gam_c * dm_all.unsqueeze(0), math.log(0.02), math.log(2000.0))
            d_ij = torch.exp(log_d_ij)
            log_k = torch.log(rho_c / math.pi) - log_d_ij - (1.0 + rho_c) * torch.log1p(r2_mat / d_ij)
            log_trig = torch.logsumexp(log_pi + log_k, dim=-1)

            lp_mix = torch.logaddexp(
                torch.log(w_bg_c) + lp_bg[c0:c1],
                torch.log(1.0 - w_bg_c) + log_trig,
            )
            lp_sp_chunks.append(torch.where(has_parent, lp_mix, lp_bg[c0:c1]))

        ll_space = torch.sum(torch.cat(lp_sp_chunks, dim=0))

        beta, eta, gamma = self.decode_mag_params(h_before)
        ll_mag = torch.sum(self.log_mag_pdf(cache["dm_h"][tgt_idx_t], beta, eta, gamma))

        ll_total = ll_time + ll_space + ll_mag
        return {
            "ll_total": ll_total,
            "ll_time": ll_time,
            "ll_space": ll_space,
            "ll_mag": ll_mag,
            "lambda_obs": lam_obs,
            "n_tgt": n_tgt,
        }


@torch.no_grad()
def _rollout_branching_neural_tpp_batch(
    model: BranchingSpatialNeuralTPP,
    seq: dict,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    grid_sizes: tuple[int, ...] = (12, 30),
    compute_space_mag_L: bool = True,
    seed: int = 42,
    max_events_per_sim: int = 2500,
) -> dict:
    """Single-model vectorized rollout returning raw count/grid arrays and initial parent-bank size."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    R_seq = float(seq["radius_km"])
    log_mu_pre = math.log(max(float(seq["mu_pre_day"]), 1e-4))
    main_dm = float(seq["main_dm"])
    log_depth = math.log1p(max(float(seq["main_depth_km"]), 0.0))

    cache_pre = build_causal_event_tensors(seq, t_start, device=device, dtype=dtype)
    h0 = torch.tanh(model.init_h_net(cache_pre["static_ctx"])).view(1, 1, model.hidden_dim)
    if cache_pre["n_events"] > 0:
        x_in = model.in_norm(cache_pre["feats"]).unsqueeze(0)
        h_seq, _ = model.gru(x_in, h0)
        h_hist = h_seq[0]
        h_start = h_hist[-1]
        t_prev_0 = float(cache_pre["t_h_np"][-1])
        xy_prev_0 = cache_pre["xy_h"][-1]
        u_pre, ld_pre = model.decode_parent_params(h_hist)
        t_pre_t = torch.tensor(cache_pre["t_h_np"], device=device, dtype=dtype)
        xy_pre_t = cache_pre["xy_h"]
        dm_pre_t = cache_pre["dm_h"]
        n_pre = int(len(t_pre_t))
    else:
        h_start = h0.view(model.hidden_dim)
        t_prev_0 = float(t_start)
        xy_prev_0 = torch.zeros(2, device=device, dtype=dtype)
        t_pre_t = torch.zeros(0, device=device, dtype=dtype)
        xy_pre_t = torch.zeros((0, 2), device=device, dtype=dtype)
        dm_pre_t = torch.zeros(0, device=device, dtype=dtype)
        u_pre = torch.zeros(0, device=device, dtype=dtype)
        ld_pre = torch.zeros(0, device=device, dtype=dtype)
        n_pre = 0

    B = n_sims
    # Exact untruncated parent bank: retains ALL pre-cutoff parents (incl. mainshock) + all simulated events
    cap_p = max(n_pre + max_events_per_sim, 64)
    buf_t = torch.zeros((B, cap_p), device=device, dtype=dtype)
    buf_xy = torch.zeros((B, cap_p, 2), device=device, dtype=dtype)
    buf_dm = torch.zeros((B, cap_p), device=device, dtype=dtype)
    buf_u = torch.zeros((B, cap_p), device=device, dtype=dtype)
    buf_ld = torch.zeros((B, cap_p), device=device, dtype=dtype)
    if n_pre > 0:
        buf_t[:, :n_pre] = t_pre_t.unsqueeze(0)
        buf_xy[:, :n_pre] = xy_pre_t.unsqueeze(0)
        buf_dm[:, :n_pre] = dm_pre_t.unsqueeze(0)
        buf_u[:, :n_pre] = u_pre.unsqueeze(0)
        buf_ld[:, :n_pre] = ld_pre.unsqueeze(0)
        n_par = torch.full((B,), n_pre, device=device, dtype=torch.long)
    else:
        n_par = torch.zeros((B,), device=device, dtype=torch.long)

    h_cur = h_start.unsqueeze(0).expand(B, -1).contiguous()
    t_last = torch.full((B,), t_prev_0, device=device, dtype=dtype)
    xy_last = xy_prev_0.unsqueeze(0).expand(B, -1).contiguous()
    active = torch.ones((B,), device=device, dtype=torch.bool)
    first_step = True

    bg_xy_bank = seq["pre_bg_xy"]
    bg_bank_t = torch.tensor(bg_xy_bank, device=device, dtype=dtype) if len(bg_xy_bank) > 0 else None

    grid_edges_by_g = {g: np.linspace(-R_seq, R_seq, g + 1) for g in grid_sizes}
    mag_edges = np.arange(0.0, 5.25, 0.25)
    n_sm_mag = len(SM_MAG_EDGES) - 1
    sim_counts = np.zeros(B, dtype=np.float64)
    sim_sp_by_g = {g: np.zeros((B, g, g), dtype=np.float32) for g in grid_sizes}
    sim_sm_by_g = (
        {g: np.zeros((B, g, g, n_sm_mag), dtype=np.float32) for g in grid_sizes}
        if compute_space_mag_L else None
    )
    sim_mg_all = np.zeros((B, len(mag_edges) - 1), dtype=np.float64)
    col_arange = torch.arange(cap_p, device=device).unsqueeze(0)

    for _ in range(max_events_per_sim):
        if not bool(active.any().item()):
            break
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        n_act = int(act_idx.numel())
        h_a = h_cur[act_idx]
        t_l_a = t_last[act_idx]

        lp, mu, sg = model.decode_time_params(h_a)
        if first_step:
            tau_left = torch.clamp(float(t_start) - t_l_a, min=0.0)
            first_step = False
        else:
            tau_left = torch.zeros(n_act, device=device, dtype=dtype)

        tau = _sample_truncated_lnm_batch(lp, mu, sg, tau_left, gen)
        t_new = t_l_a + tau
        in_win = t_new < float(t_end)
        if not bool(in_win.any().item()):
            active[act_idx] = False
            break

        done_idx = act_idx[~in_win]
        active[done_idx] = False

        keep_local = torch.nonzero(in_win, as_tuple=False).squeeze(-1)
        keep_idx = act_idx[keep_local]
        n_k = int(keep_idx.numel())
        h_k = h_a[keep_local]
        tau_k = tau[keep_local]
        t_k = t_new[keep_local]

        beta_k, eta_k, gam_k = model.decode_mag_params(h_k)
        u_exp = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0 - 1e-7)
        dm_k = -torch.log(1.0 - u_exp) / beta_k
        acc = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < (1.0 - eta_k * torch.exp(-gam_k * dm_k))
        for _ in range(15):
            if bool(acc.all().item()):
                break
            u_e2 = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0 - 1e-7)
            dm_try = -torch.log(1.0 - u_e2) / beta_k
            acc_try = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < (
                1.0 - eta_k * torch.exp(-gam_k * dm_try)
            )
            take = (~acc) & acc_try
            dm_k = torch.where(take, dm_try, dm_k)
            acc = acc | acc_try
        dm_k = torch.clamp(dm_k, min=0.0, max=5.0)

        bsp = model.decode_branch_space_params(h_k)
        n_p_k = n_par[keep_idx]
        max_p_now = int(n_p_k.max().item()) if n_k > 0 else 0
        is_bg = (torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < bsp["w_bg"]) | (n_p_k == 0)

        # Exact p_bg(x): 70% 15 km Gaussian KDE around pre-mainshock background + 30% uniform disk D_R
        rad_u = R_seq * torch.sqrt(torch.rand((n_k,), device=device, dtype=dtype, generator=gen))
        ang_u = 2.0 * math.pi * torch.rand((n_k,), device=device, dtype=dtype, generator=gen)
        xy_unif = torch.stack([rad_u * torch.cos(ang_u), rad_u * torch.sin(ang_u)], dim=-1)
        if bg_bank_t is not None and len(bg_bank_t) > 0:
            use_kde = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < 0.7
            bg_choice = torch.randint(0, len(bg_bank_t), (n_k,), device=device, generator=gen)
            xy_kde = bg_bank_t[bg_choice] + torch.randn((n_k, 2), device=device, dtype=dtype, generator=gen) * 15.0
            xy_bg = torch.where(use_kde.unsqueeze(-1), xy_kde, xy_unif)
        else:
            xy_bg = xy_unif

        if max_p_now > 0:
            bt = buf_t[keep_idx, :max_p_now]
            bxy = buf_xy[keep_idx, :max_p_now]
            bdm = buf_dm[keep_idx, :max_p_now]
            bu = buf_u[keep_idx, :max_p_now]
            bld = buf_ld[keep_idx, :max_p_now]
            vmask = col_arange[:, :max_p_now] < n_p_k.unsqueeze(1)
            dt_m = torch.clamp(t_k.unsqueeze(1) - bt, min=1e-7)
            logits_m = bu + bsp["alpha_sp"].unsqueeze(1) * bdm - bsp["p_sp"].unsqueeze(1) * torch.log(dt_m + bsp["c_sp"].unsqueeze(1))
            logits_m = logits_m.masked_fill(~vmask, -1e9)
            probs_m = F.softmax(logits_m, dim=-1)
            p_pick = torch.multinomial(probs_m, num_samples=1, generator=gen).squeeze(-1)
            rows_k = torch.arange(n_k, device=device)
            par_xy = bxy[rows_k, p_pick]
            par_dm = bdm[rows_k, p_pick]
            par_ld = bld[rows_k, p_pick]
            d_draw = torch.exp(torch.clamp(par_ld + bsp["gamma_sp"] * par_dm, math.log(0.02), math.log(2000.0)))
            u_r = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0)
            r_off = torch.sqrt(torch.clamp(d_draw * (torch.pow(u_r, -1.0 / bsp["rho"]) - 1.0), min=0.0))
            ang_o = 2.0 * math.pi * torch.rand((n_k,), device=device, dtype=dtype, generator=gen)
            xy_trig = par_xy + torch.stack([r_off * torch.cos(ang_o), r_off * torch.sin(ang_o)], dim=-1)
            xy_k = torch.where(is_bg.unsqueeze(-1), xy_bg, xy_trig)
        else:
            xy_k = xy_bg

        in_disk = torch.hypot(xy_k[:, 0], xy_k[:, 1]) <= R_seq
        if bool(in_disk.any().item()):
            k_np = keep_idx[in_disk].detach().cpu().numpy()
            xy_np = xy_k[in_disk].detach().cpu().numpy()
            dm_np = dm_k[in_disk].detach().cpu().numpy()
            np.add.at(sim_counts, k_np, 1.0)
            xc = np.clip(xy_np[:, 0], -R_seq + 1e-6, R_seq - 1e-6)
            yc = np.clip(xy_np[:, 1], -R_seq + 1e-6, R_seq - 1e-6)
            mc = np.clip(dm_np, 0.0, mag_edges[-1] - 1e-6)
            mi = np.clip(np.searchsorted(mag_edges, mc, side="right") - 1, 0, len(mag_edges) - 2)
            np.add.at(sim_mg_all, (k_np, mi), 1.0)
            smi = np.clip(np.searchsorted(SM_MAG_EDGES, np.clip(dm_np, 0.0, SM_MAG_EDGES[-1] - 1e-6), side="right") - 1, 0, n_sm_mag - 1)
            for g in grid_sizes:
                ge = grid_edges_by_g[g]
                xi = np.clip(np.searchsorted(ge, xc, side="right") - 1, 0, g - 1)
                yi = np.clip(np.searchsorted(ge, yc, side="right") - 1, 0, g - 1)
                np.add.at(sim_sp_by_g[g], (k_np, xi, yi), 1.0)
                if sim_sm_by_g is not None:
                    np.add.at(sim_sm_by_g[g], (k_np, xi, yi, smi), 1.0)

        xy_cl = torch.clamp(xy_k, -R_seq, R_seq)
        r_n = torch.hypot(xy_cl[:, 0], xy_cl[:, 1]) / max(R_seq, 1.0)
        feats_k = torch.stack([
            torch.log(torch.clamp(tau_k, min=1e-7)),
            dm_k,
            xy_cl[:, 0] / max(R_seq, 1.0),
            xy_cl[:, 1] / max(R_seq, 1.0),
            r_n,
            torch.arcsinh(t_k),
            (t_k >= 0.0).to(dtype),
            torch.full((n_k,), log_mu_pre, device=device, dtype=dtype),
            torch.full((n_k,), main_dm, device=device, dtype=dtype),
            torch.full((n_k,), log_depth, device=device, dtype=dtype),
        ], dim=-1)
        x_step = model.in_norm(feats_k).unsqueeze(1)
        h_out, _ = model.gru(x_step, h_k.unsqueeze(0))
        h_new = h_out.squeeze(1)
        h_cur[keep_idx] = h_new
        t_last[keep_idx] = t_k
        xy_last[keep_idx] = xy_k

        u_new, ld_new = model.decode_parent_params(h_new)
        if bool(in_disk.any().item()):
            w_idx = keep_idx[in_disk]
            pos = n_par[w_idx]
            buf_t[w_idx, pos] = t_k[in_disk]
            buf_xy[w_idx, pos] = xy_k[in_disk]
            buf_dm[w_idx, pos] = dm_k[in_disk]
            buf_u[w_idx, pos] = u_new[in_disk]
            buf_ld[w_idx, pos] = ld_new[in_disk]
            n_par[w_idx] = pos + 1

    return {
        "sim_counts": sim_counts,
        "sim_sp_by_g": sim_sp_by_g,
        "sim_sm_by_g": sim_sm_by_g,
        "sim_mg_all": sim_mg_all,
        "n_runaway_sims": int(np.sum(sim_counts >= max_events_per_sim)),
        "n_pre_init": n_pre,
        "parent_bank_capacity": cap_p,
    }


@torch.no_grad()
def simulate_branching_neural_tpp_mixture_csep(
    models: list[BranchingSpatialNeuralTPP],
    seq: dict,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    grid_sizes: tuple[int, ...] = (12, 30),
    compute_space_mag_L: bool = True,
    seed: int = 42,
    max_events_per_sim: int = 2500,
) -> dict:
    """Exact multi-seed epistemic mixture 1,000-sim Zero-Drop CSEP simulator for BranchingSpatialNeuralTPP."""
    n_seeds = len(models)
    assert n_seeds >= 1
    per_seed = n_sims // n_seeds
    R_seq = float(seq["radius_km"])

    all_counts = []
    all_mg = []
    all_sp = {g: [] for g in grid_sizes}
    all_sm = {g: [] for g in grid_sizes} if compute_space_mag_L else None
    n_run = 0

    for si, mdl in enumerate(models):
        ns = per_seed + (1 if si < (n_sims - per_seed * n_seeds) else 0)
        if ns <= 0:
            continue
        batch = _rollout_branching_neural_tpp_batch(
            mdl,
            seq,
            t_start=t_start,
            t_end=t_end,
            n_sims=ns,
            grid_sizes=grid_sizes,
            compute_space_mag_L=compute_space_mag_L,
            seed=seed + 1009 * si,
            max_events_per_sim=max_events_per_sim,
        )
        n_run += batch["n_runaway_sims"]
        all_counts.append(batch["sim_counts"])
        all_mg.append(batch["sim_mg_all"])
        for g in grid_sizes:
            all_sp[g].append(batch["sim_sp_by_g"][g])
            if all_sm is not None:
                all_sm[g].append(batch["sim_sm_by_g"][g])

    sim_counts = np.concatenate(all_counts, axis=0)
    sim_mg_all = np.concatenate(all_mg, axis=0)
    o_mask = (seq["t_days_np"] >= t_start) & (seq["t_days_np"] < t_end)
    xy_obs = seq["xy_km_np"][o_mask]
    dm_obs = seq["dm_np"][o_mask]
    g0 = grid_sizes[0]
    sp0 = np.concatenate(all_sp[g0], axis=0).astype(np.float64)
    sm0 = np.concatenate(all_sm[g0], axis=0) if all_sm is not None else None
    out = evaluate_csep_from_sims(
        xy_obs=xy_obs,
        dm_obs=dm_obs,
        sim_counts=sim_counts,
        sim_sp_all=sp0,
        sim_mg_all=sim_mg_all,
        radius_km=R_seq,
        is_post_pred=True,
        sim_sm_all=sm0,
    )
    for g_ex in grid_sizes[1:]:
        sp_ex = np.concatenate(all_sp[g_ex], axis=0).astype(np.float64)
        sm_ex = np.concatenate(all_sm[g_ex], axis=0) if all_sm is not None else None
        out[f"grid_{g_ex}"] = evaluate_csep_from_sims(
            xy_obs=xy_obs,
            dm_obs=dm_obs,
            sim_counts=sim_counts,
            sim_sp_all=sp_ex,
            sim_mg_all=sim_mg_all,
            radius_km=R_seq,
            is_post_pred=True,
            sim_sm_all=sm_ex,
        )
    out["n_runaway_sims"] = int(n_run)
    out["n_supercritical_draws"] = 0
    out["frac_supercritical"] = 0.0
    out["frac_br_ge_2"] = 0.0
    out["frac_br_ge_5"] = 0.0
    return out


@torch.no_grad()
def simulate_branching_neural_tpp_csep(
    model: BranchingSpatialNeuralTPP,
    seq: dict,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    grid_sizes: tuple[int, ...] = (12, 30),
    compute_space_mag_L: bool = True,
    seed: int = 42,
    max_events_per_sim: int = 2500,
) -> dict:
    """Exact vectorized autoregressive 1,000-sim Zero-Drop CSEP simulator for BranchingSpatialNeuralTPP."""
    return simulate_branching_neural_tpp_mixture_csep(
        [model],
        seq,
        t_start=t_start,
        t_end=t_end,
        n_sims=n_sims,
        grid_sizes=grid_sizes,
        compute_space_mag_L=compute_space_mag_L,
        seed=seed,
        max_events_per_sim=max_events_per_sim,
    )


@torch.no_grad()
def verify_neural_tpp_integrals(model: NeuralSTPP_RECAST, seq: dict, t_start: float, t_end: float) -> dict:
    """Verify exact temporal PDF/survival normalization, compensator parity, and 2D spatial/mag integrals."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cache = build_causal_event_tensors(seq, t_end, device=device, dtype=dtype)
    h0 = torch.tanh(self.init_h_net(cache["static_ctx"])) if False else torch.tanh(model.init_h_net(cache["static_ctx"]))
    h_vec = h0.unsqueeze(0)

    # 1. Temporal integral: integral_0^inf f_T(tau) dtau == 1 (via change of vars u = log(tau))
    lp, mu, sg = model.decode_time_params(h_vec)
    gl_x, gl_w = np.polynomial.legendre.leggauss(128)
    # Integrate log_tau in [-20, 12]
    a_u, b_u = -20.0, 12.0
    u_g = 0.5 * (b_u - a_u) * gl_x + 0.5 * (a_u + b_u)
    w_u = 0.5 * (b_u - a_u) * gl_w
    tau_g = torch.tensor(np.exp(u_g), device=device, dtype=dtype)
    lf_g, ls_g = model.log_time_pdf_and_surv(
        tau_g, lp.expand(len(u_g), -1), mu.expand(len(u_g), -1), sg.expand(len(u_g), -1)
    )
    # integral f(tau) dtau = integral f(e^u) e^u du
    time_pdf_int = float(np.sum(np.exp(lf_g.cpu().numpy() + u_g) * w_u))

    # Check hazard integral = -log S(tau_b) + log S(tau_a) on [0.01, 1.5]
    a_t, b_t = 0.01, 1.5
    gx_h, gw_h = np.polynomial.legendre.leggauss(64)
    t_q = 0.5 * (b_t - a_t) * gx_h + 0.5 * (a_t + b_t)
    w_q = 0.5 * (b_t - a_t) * gw_h
    tq_t = torch.tensor(t_q, device=device, dtype=dtype)
    lf_q, ls_q = model.log_time_pdf_and_surv(
        tq_t, lp.expand(len(t_q), -1), mu.expand(len(t_q), -1), sg.expand(len(t_q), -1)
    )
    haz_num = float(np.sum(np.exp((lf_q - ls_q).cpu().numpy()) * w_q))
    ls_a = float(model.log_time_surv(torch.tensor([a_t], device=device, dtype=dtype), lp, mu, sg)[0].item())
    ls_b = float(model.log_time_surv(torch.tensor([b_t], device=device, dtype=dtype), lp, mu, sg)[0].item())
    haz_ana = -(ls_b - ls_a)
    haz_ratio = haz_ana / max(haz_num, 1e-30)

    # 2. Spatial 2D integral of the 3 neural Lomax components (bg_kde tested separately)
    sp = model.decode_space_params(h_vec)
    rho = float(sp["rho"][0].item())
    d_m = float(sp["d_main"][0].item())
    gx_r, gw_r = np.polynomial.legendre.leggauss(64)
    u_r = 0.25 * math.pi * (gx_r + 1.0)
    du_r = 0.25 * math.pi * gw_r
    r_grid = math.sqrt(d_m) * np.tan(u_r)
    dr_grid = math.sqrt(d_m) / (np.cos(u_r) ** 2) * du_r
    sp_int = float(np.sum(2.0 * math.pi * r_grid * dr_grid * (rho / (math.pi * d_m)) * (1.0 + r_grid ** 2 / d_m) ** (-(1.0 + rho))))

    # 3. Magnitude 1D integral on [0, 20]
    beta, eta, gamma = model.decode_mag_params(h_vec)
    dm_q = 10.0 * (gx_h + 1.0)
    wdm_q = 10.0 * gw_h
    lp_m = model.log_mag_pdf(
        torch.tensor(dm_q, device=device, dtype=dtype),
        beta.expand(len(dm_q)),
        eta.expand(len(dm_q)),
        gamma.expand(len(dm_q)),
    )
    mag_int = float(np.sum(np.exp(lp_m.cpu().numpy()) * wdm_q))

    return {
        "time_pdf_integral": time_pdf_int,
        "hazard_ratio": haz_ratio,
        "spatial_lomax_integral": sp_int,
        "mag_pdf_integral": mag_int,
        "pass": (
            abs(time_pdf_int - 1.0) < 1e-3
            and abs(haz_ratio - 1.0) < 1e-3
            and abs(sp_int - 1.0) < 1e-4
            and abs(mag_int - 1.0) < 1e-3
        ),
    }


def _sample_truncated_lnm_batch(
    log_pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    tau_left: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """Exact vectorized sampling from K-component Log-Normal Mixture conditioned on tau >= tau_left."""
    B, K = log_pi.shape
    device = log_pi.device
    dtype = log_pi.dtype

    has_left = tau_left > 1e-9
    z_left = torch.where(
        has_left.unsqueeze(-1),
        (torch.log(torch.clamp(tau_left, min=1e-7)).unsqueeze(-1) - mu) / sigma,
        torch.full_like(mu, -20.0),
    )
    log_surv_k = torch.special.log_ndtr(-z_left)
    log_w = log_pi + log_surv_k
    probs = F.softmax(log_w, dim=-1)
    comp = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)  # (B,)

    b_idx = torch.arange(B, device=device)
    mu_c = mu[b_idx, comp]
    sg_c = sigma[b_idx, comp]
    zl_c = z_left[b_idx, comp]

    # Exact inverse-CDF for standard normal truncated below at zl_c
    # Phi(-zl_c) = 0.5 * erfc(zl_c / sqrt(2)); sample u in (0, Phi(-zl_c)) -> z = sqrt(2) * erfinv(1 - 2u)
    p_surv = torch.clamp(0.5 * torch.erfc(zl_c / math.sqrt(2.0)), min=1e-12, max=1.0)
    u01 = torch.rand((B,), device=device, dtype=dtype, generator=gen)
    u = torch.clamp(u01 * p_surv, min=1e-12, max=1.0 - 1e-7)
    z_inv = math.sqrt(2.0) * torch.erfinv(torch.clamp(1.0 - 2.0 * u, min=-1.0 + 1e-6, max=1.0 - 1e-6))
    # Tail fallback for extreme truncation zl_c > 5.0 (exponential tail)
    exp_tail = -torch.log(torch.clamp(1.0 - u01, min=1e-12)) / torch.clamp(zl_c, min=1.0)
    z_draw = torch.where(zl_c > 5.0, zl_c + exp_tail, torch.maximum(z_inv, zl_c))
    tau = torch.exp(torch.clamp(mu_c + sg_c * z_draw, min=-16.0, max=8.0))
    return torch.maximum(tau, tau_left)


@torch.no_grad()
def simulate_neural_tpp_csep(
    model: NeuralSTPP_RECAST,
    seq: dict,
    t_start: float,
    t_end: float,
    n_sims: int = 1000,
    seed: int = 42,
    max_events_per_sim: int = 1500,
) -> dict:
    """Exact vectorized autoregressive 1,000-sim Zero-Drop CSEP simulator for NeuralTPP_RECAST."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rng_np = np.random.default_rng(seed)

    R_seq = float(seq["radius_km"])
    log_mu_pre = math.log(max(float(seq["mu_pre_day"]), 1e-4))
    main_dm = float(seq["main_dm"])
    log_depth = math.log1p(max(float(seq["main_depth_km"]), 0.0))

    # Encode strictly pre-forecast history t < t_start ONCE
    cache_pre = build_causal_event_tensors(seq, t_start, device=device, dtype=dtype)
    h0 = torch.tanh(model.init_h_net(cache_pre["static_ctx"])).view(1, 1, model.hidden_dim)
    if cache_pre["n_events"] > 0:
        x_in = model.in_norm(cache_pre["feats"]).unsqueeze(0)
        h_seq, _ = model.gru(x_in, h0)
        h_start = h_seq[0, -1, :]
        t_prev_0 = float(cache_pre["t_h_np"][-1])
        xy_prev_0 = cache_pre["xy_h"][-1]
        cent_0 = cache_pre["cent_after"][-1]
        # Recover weighted centroid sum scale at t_start (approximate running mass = 1.0 + sum decayed)
        t_h = cache_pre["t_h_np"]
        dm_h = cache_pre["dm_h_np"]
        w_sum_0 = float(np.sum(np.exp(np.clip(0.8 * dm_h, 0.0, 5.0)) * np.exp(-0.5 * np.maximum(t_prev_0 - t_h, 0.0))))
        w_sum_0 = max(w_sum_0, 1e-6)
    else:
        h_start = h0.view(model.hidden_dim)
        t_prev_0 = float(t_start)
        xy_prev_0 = torch.zeros(2, device=device, dtype=dtype)
        cent_0 = torch.zeros(2, device=device, dtype=dtype)
        w_sum_0 = 1e-6

    # Batched state across n_sims parallel rollouts
    B = n_sims
    h_cur = h_start.unsqueeze(0).expand(B, -1).contiguous()
    t_last = torch.full((B,), t_prev_0, device=device, dtype=dtype)
    xy_last = xy_prev_0.unsqueeze(0).expand(B, -1).contiguous()
    w_sum = torch.full((B,), w_sum_0, device=device, dtype=dtype)
    wx = (cent_0 * w_sum_0).unsqueeze(0).expand(B, -1).contiguous()
    active = torch.ones((B,), device=device, dtype=torch.bool)
    first_step = True

    bg_xy_bank = seq["pre_bg_xy"]
    bg_bank_t = torch.tensor(bg_xy_bank, device=device, dtype=dtype) if len(bg_xy_bank) > 0 else None

    grid_edges = np.linspace(-R_seq, R_seq, 13)
    mag_edges = np.arange(0.0, 5.25, 0.25)
    sim_counts = np.zeros(B, dtype=np.float64)
    sim_sp_all = np.zeros((B, 12, 12), dtype=np.float64)
    sim_mg_all = np.zeros((B, len(mag_edges) - 1), dtype=np.float64)

    for _ in range(max_events_per_sim):
        if not bool(active.any().item()):
            break
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        n_act = int(act_idx.numel())
        h_a = h_cur[act_idx]
        t_l_a = t_last[act_idx]

        lp, mu, sg = model.decode_time_params(h_a)
        if first_step:
            tau_left = torch.clamp(float(t_start) - t_l_a, min=0.0)
            first_step = False
        else:
            tau_left = torch.zeros(n_act, device=device, dtype=dtype)

        tau = _sample_truncated_lnm_batch(lp, mu, sg, tau_left, gen)
        t_new = t_l_a + tau
        in_win = t_new < float(t_end)
        if not bool(in_win.any().item()):
            active[act_idx] = False
            break

        # Deactivate finished trajectories
        done_idx = act_idx[~in_win]
        active[done_idx] = False

        keep_local = torch.nonzero(in_win, as_tuple=False).squeeze(-1)
        keep_idx = act_idx[keep_local]
        n_k = int(keep_idx.numel())
        h_k = h_a[keep_local]
        tau_k = tau[keep_local]
        t_k = t_new[keep_local]
        xy_l_k = xy_last[keep_idx]
        cent_k = wx[keep_idx] / torch.clamp(w_sum[keep_idx].unsqueeze(-1), min=1e-6)

        # Sample magnitude (rejection sampling vectorized, 16 tries -> >99.99% exact)
        beta_k, eta_k, gam_k = model.decode_mag_params(h_k)
        u_exp = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0 - 1e-7)
        dm_k = -torch.log(1.0 - u_exp) / beta_k
        acc = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < (1.0 - eta_k * torch.exp(-gam_k * dm_k))
        for _ in range(15):
            if bool(acc.all().item()):
                break
            u_e2 = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0 - 1e-7)
            dm_try = -torch.log(1.0 - u_e2) / beta_k
            acc_try = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < (
                1.0 - eta_k * torch.exp(-gam_k * dm_try)
            )
            take = (~acc) & acc_try
            dm_k = torch.where(take, dm_try, dm_k)
            acc = acc | acc_try
        dm_k = torch.clamp(dm_k, min=0.0, max=5.0)

        # Sample spatial location from exact 4-component mixture
        sp = model.decode_space_params(h_k)
        w_sp = torch.exp(sp["log_w"])
        comp_s = torch.multinomial(w_sp, num_samples=1, generator=gen).squeeze(-1)  # 0=bg, 1=main, 2=last, 3=cent
        u_r = torch.clamp(torch.rand((n_k,), device=device, dtype=dtype, generator=gen), min=1e-7, max=1.0)
        ang = 2.0 * math.pi * torch.rand((n_k,), device=device, dtype=dtype, generator=gen)
        rho_k = sp["rho"]

        d_sel = torch.where(
            comp_s == 1,
            sp["d_main"],
            torch.where(comp_s == 2, sp["d_last"], sp["d_cent"]),
        )
        r_lom = torch.sqrt(torch.clamp(d_sel * (torch.pow(u_r, -1.0 / rho_k) - 1.0), min=0.0))
        off_lom = torch.stack([r_lom * torch.cos(ang), r_lom * torch.sin(ang)], dim=-1)

        center_sel = torch.where(
            (comp_s == 1).unsqueeze(-1),
            torch.zeros_like(xy_l_k),
            torch.where((comp_s == 2).unsqueeze(-1), xy_l_k, cent_k + sp["off_cent"]),
        )
        xy_lom = center_sel + off_lom

        # Background sample for comp_s == 0
        rad_bg = R_seq * torch.sqrt(torch.rand((n_k,), device=device, dtype=dtype, generator=gen))
        ang_bg = 2.0 * math.pi * torch.rand((n_k,), device=device, dtype=dtype, generator=gen)
        xy_bg = torch.stack([rad_bg * torch.cos(ang_bg), rad_bg * torch.sin(ang_bg)], dim=-1)
        if bg_bank_t is not None:
            use_kde = torch.rand((n_k,), device=device, dtype=dtype, generator=gen) < 0.7
            pick = torch.randint(0, len(bg_bank_t), (n_k,), device=device, generator=gen)
            xy_kde = bg_bank_t[pick] + torch.randn((n_k, 2), device=device, dtype=dtype, generator=gen) * 15.0
            xy_bg = torch.where(use_kde.unsqueeze(-1), xy_kde, xy_bg)

        xy_k = torch.where((comp_s == 0).unsqueeze(-1), xy_bg, xy_lom)
        in_disk = torch.hypot(xy_k[:, 0], xy_k[:, 1]) <= R_seq

        # Record accepted in-disk events into CSEP histograms
        if bool(in_disk.any().item()):
            ki_np = keep_idx[in_disk].cpu().numpy()
            xy_np = xy_k[in_disk].cpu().numpy()
            dm_np = dm_k[in_disk].cpu().numpy()
            xc = np.clip(xy_np[:, 0], -R_seq + 1e-6, R_seq - 1e-6)
            yc = np.clip(xy_np[:, 1], -R_seq + 1e-6, R_seq - 1e-6)
            ix = np.clip(np.searchsorted(grid_edges, xc, side="right") - 1, 0, 11)
            iy = np.clip(np.searchsorted(grid_edges, yc, side="right") - 1, 0, 11)
            im = np.clip(np.searchsorted(mag_edges, np.clip(dm_np, 0.0, mag_edges[-1] - 1e-6), side="right") - 1, 0, len(mag_edges) - 2)
            np.add.at(sim_counts, ki_np, 1.0)
            np.add.at(sim_sp_all, (ki_np, ix, iy), 1.0)
            np.add.at(sim_mg_all, (ki_np, im), 1.0)

        # Advance GRU & causal state for keep_idx
        xy_cl = torch.clamp(xy_k, -R_seq, R_seq)
        r_n = torch.hypot(xy_cl[:, 0], xy_cl[:, 1]) / max(R_seq, 1.0)
        x_step = torch.stack([
            torch.log(torch.clamp(tau_k, min=1e-7)),
            dm_k,
            xy_cl[:, 0] / max(R_seq, 1.0),
            xy_cl[:, 1] / max(R_seq, 1.0),
            r_n,
            torch.arcsinh(t_k),
            (t_k >= 0.0).to(dtype),
            torch.full((n_k,), log_mu_pre, device=device, dtype=dtype),
            torch.full((n_k,), main_dm, device=device, dtype=dtype),
            torch.full((n_k,), log_depth, device=device, dtype=dtype),
        ], dim=-1)
        x_step_n = model.in_norm(x_step).unsqueeze(1)
        _, h_next = model.gru(x_step_n, h_k.unsqueeze(0))
        h_cur[keep_idx] = h_next.squeeze(0)
        t_last[keep_idx] = t_k
        xy_last[keep_idx] = xy_cl

        dec_c = torch.exp(-0.5 * torch.clamp(tau_k, min=0.0))
        w_new = torch.exp(torch.clamp(0.8 * dm_k, max=5.0))
        w_sum[keep_idx] = w_sum[keep_idx] * dec_c + w_new
        wx[keep_idx] = wx[keep_idx] * dec_c.unsqueeze(-1) + w_new.unsqueeze(-1) * xy_cl

    t_all = seq["t_days_np"]
    o_mask = (t_all >= t_start) & (t_all < t_end)
    return evaluate_csep_from_sims(
        xy_obs=seq["xy_km_np"][o_mask],
        dm_obs=seq["dm_np"][o_mask],
        sim_counts=sim_counts,
        sim_sp_all=sim_sp_all,
        sim_mg_all=sim_mg_all,
        radius_km=R_seq,
        is_post_pred=True,
    )


def fit_neural_tpp_single(
    train_ex: list[dict],
    val_ex: Optional[list[dict]],
    wd: float,
    n_epochs: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    lr: float = 2e-3,
    early_stop: bool = False,
    model_cls=NeuralSTPP_RECAST,
) -> tuple[NeuralSTPP_RECAST, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    reg_n: dict[str, int] = {}
    for e in train_ex:
        reg_n[e["region"]] = reg_n.get(e["region"], 0) + max(e["n_tgt_pre"], 0)
    mean_n = float(np.mean(list(reg_n.values())))
    reg_w = {r: mean_n / max(float(n), 1.0) for r, n in reg_n.items()}

    model = model_cls(in_dim=EVENT_FEAT_DIM, hidden_dim=64, n_time_mix=16, dropout=0.10).to(
        device=device, dtype=dtype
    )
    # Fit feature standardization strictly on R_train events (causal context only)
    with torch.no_grad():
        all_f = torch.cat([e["cache"]["feats"] for e in train_ex if len(e["cache"]["feats"]) > 0], dim=0)
        mu_f = all_f.mean(dim=0)
        sd_f = torch.clamp(all_f.std(dim=0), min=1e-3)
        model.in_norm.set_stats(mu_f, sd_f)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=lr * 0.1)

    def eval_val():
        if not val_ex:
            return 0.0
        model.eval()
        tot_ll, tot_n = 0.0, 0
        with torch.no_grad():
            for ex in val_ex:
                r = model.eval_sequence_ll(ex["seq"], ex["t_ctx"], ex["t_end"], cache=ex["cache"])
                tot_ll += float(r["ll_total"].item())
                tot_n += r["n_tgt"]
        return tot_ll / max(tot_n, 1)

    best_val = eval_val() if early_stop else -1e18
    best_ep = n_epochs
    best_state = {k: v.clone() for k, v in model.state_dict().items()} if early_stop else None
    batch_size = 24
    no_imp = 0

    for ep in range(1, n_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_ex))
        for b0 in range(0, len(perm), batch_size):
            b_idx = perm[b0:b0 + batch_size]
            opt.zero_grad()
            denom = sum(reg_w[train_ex[int(i)]["region"]] * max(train_ex[int(i)]["n_tgt_pre"], 1) for i in b_idx)
            inv_denom = 1.0 / max(denom, 1.0)
            batch_loss = None
            for idx in b_idx:
                ex = train_ex[int(idx)]
                r = model.eval_sequence_ll(ex["seq"], ex["t_ctx"], ex["t_end"], cache=ex["cache"])
                loss_i = (-r["ll_total"] * reg_w[ex["region"]]) * inv_denom
                batch_loss = loss_i if batch_loss is None else (batch_loss + loss_i)
            if batch_loss is not None:
                batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if early_stop:
            v_sc = eval_val()
            if v_sc > best_val + 1e-4:
                best_val = v_sc
                best_ep = ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 5:
                    break

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_val, best_ep


def select_neural_tpp_hp_inner_loro(
    all_ex: list[dict],
    device: torch.device,
    dtype: torch.dtype,
    model_cls=NeuralSTPP_RECAST,
) -> tuple[float, int, float]:
    """Nested region-disjoint 4-fold inner-LORO strictly inside R_train (uncapped convergence)."""
    inner_regs = sorted(list({e["region"] for e in all_ex}))
    groups = [set(inner_regs[i::4]) for i in range(4)]
    wd_grid = [1e-4, 1e-3, 1e-2]
    best_wd, best_ep, best_sc = 1e-3, 16, -1e18
    for wd in wd_grid:
        scs, eps = [], []
        for g_val in groups:
            ex_tr = [e for e in all_ex if e["region"] not in g_val]
            ex_va = [e for e in all_ex if e["region"] in g_val and e["t_ctx"] in (0.25, 1.0)]
            _, vs, ve = fit_neural_tpp_single(
                ex_tr, ex_va, wd=wd, n_epochs=40, seed=7, device=device, dtype=dtype, early_stop=True, model_cls=model_cls
            )
            scs.append(vs)
            eps.append(ve)
        msc = float(np.mean(scs))
        mep = max(4, int(round(float(np.median(eps)))))
        if msc > best_sc:
            best_sc, best_wd, best_ep = msc, wd, mep
    return best_wd, best_ep, best_sc


def benchmark_neural_tpp_latency(model: NeuralSTPP_RECAST, seq: dict, t_ctx: float = 0.25) -> dict:
    """Measure single-sequence context encoding + head decoding latency (1-thread CPU & GPU)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    res: dict = {}
    if torch.cuda.is_available() and device.type == "cuda":
        c_gpu = build_causal_event_tensors(seq, t_ctx, device=device, dtype=dtype)
        with torch.no_grad():
            for _ in range(20):
                h0 = torch.tanh(model.init_h_net(c_gpu["static_ctx"])).view(1, 1, model.hidden_dim)
                hs, _ = model.gru(model.in_norm(c_gpu["feats"]).unsqueeze(0), h0)
                _ = model.decode_time_params(hs[:, -1, :])
                _ = model.decode_space_params(hs[:, -1, :])
                _ = model.decode_mag_params(hs[:, -1, :])
            torch.cuda.synchronize()
            ts = []
            for _ in range(200):
                t0 = time.perf_counter()
                h0 = torch.tanh(model.init_h_net(c_gpu["static_ctx"])).view(1, 1, model.hidden_dim)
                hs, _ = model.gru(model.in_norm(c_gpu["feats"]).unsqueeze(0), h0)
                _ = model.decode_time_params(hs[:, -1, :])
                _ = model.decode_space_params(hs[:, -1, :])
                _ = model.decode_mag_params(hs[:, -1, :])
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        res["gpu_batch1_ms"] = {
            "median": round(float(np.median(ts)), 4),
            "p95": round(float(np.percentile(ts, 95)), 4),
            "p99": round(float(np.percentile(ts, 99)), 4),
        }

    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    m_cpu = NeuralSTPP_RECAST(in_dim=model.in_dim, hidden_dim=model.hidden_dim, n_time_mix=model.n_time_mix, dropout=0.0).to("cpu").float().eval()
    m_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    c_cpu = build_causal_event_tensors(seq, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
    with torch.no_grad():
        for _ in range(20):
            h0 = torch.tanh(m_cpu.init_h_net(c_cpu["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
            hs, _ = m_cpu.gru(m_cpu.in_norm(c_cpu["feats"]).unsqueeze(0), h0)
            _ = m_cpu.decode_time_params(hs[:, -1, :])
            _ = m_cpu.decode_space_params(hs[:, -1, :])
            _ = m_cpu.decode_mag_params(hs[:, -1, :])
        ts_c = []
        for _ in range(200):
            t0 = time.perf_counter()
            h0 = torch.tanh(m_cpu.init_h_net(c_cpu["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
            hs, _ = m_cpu.gru(m_cpu.in_norm(c_cpu["feats"]).unsqueeze(0), h0)
            _ = m_cpu.decode_time_params(hs[:, -1, :])
            _ = m_cpu.decode_space_params(hs[:, -1, :])
            _ = m_cpu.decode_mag_params(hs[:, -1, :])
            ts_c.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_thr)
    res["cpu_1thread_batch1_ms"] = {
        "median": round(float(np.median(ts_c)), 4),
        "p95": round(float(np.percentile(ts_c, 95)), 4),
        "p99": round(float(np.percentile(ts_c, 99)), 4),
    }

    # End-to-end 1-thread CPU timing INCLUDING build_causal_event_tensors
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(10):
            c_e = build_causal_event_tensors(seq, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
            h0 = torch.tanh(m_cpu.init_h_net(c_e["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
            hs, _ = m_cpu.gru(m_cpu.in_norm(c_e["feats"]).unsqueeze(0), h0)
            _ = m_cpu.decode_time_params(hs[:, -1, :])
            _ = m_cpu.decode_space_params(hs[:, -1, :])
            _ = m_cpu.decode_mag_params(hs[:, -1, :])
        ts_e2e = []
        for _ in range(80):
            t0 = time.perf_counter()
            c_e = build_causal_event_tensors(seq, t_ctx, device=torch.device("cpu"), dtype=torch.float32)
            h0 = torch.tanh(m_cpu.init_h_net(c_e["static_ctx"])).view(1, 1, m_cpu.hidden_dim)
            hs, _ = m_cpu.gru(m_cpu.in_norm(c_e["feats"]).unsqueeze(0), h0)
            _ = m_cpu.decode_time_params(hs[:, -1, :])
            _ = m_cpu.decode_space_params(hs[:, -1, :])
            _ = m_cpu.decode_mag_params(hs[:, -1, :])
            ts_e2e.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_thr)
    res["cpu_1thread_end_to_end_ms"] = {
        "median": round(float(np.median(ts_e2e)), 4),
        "p95": round(float(np.percentile(ts_e2e, 95)), 4),
        "p99": round(float(np.percentile(ts_e2e, 99)), 4),
        "n_ctx_events": int(len(c_cpu["feats"])),
    }
    return res
