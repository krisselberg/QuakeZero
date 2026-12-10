"""QuakeZero amortized Bayesian ETAS+STAI posterior network and training routines."""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from quakezero.dataset import extract_causal_context_features
from quakezero.etas_core import eval_sequence_ll

TRAIN_WINDOWS = [
    (1.0 / 24.0, 1.5),
    (0.25, 3.0),
    (1.00, 7.0),
    (2.00, 7.0),
]

OP_CURVE_T_CTX = [
    ("1h", 1.0 / 24.0),
    ("3h", 3.0 / 24.0),
    ("6h", 6.0 / 24.0),
    ("12h", 12.0 / 24.0),
    ("24h", 1.0),
    ("72h", 3.0),
]


def compute_causal_ctx_bundle(seq: dict, theta_global: torch.Tensor, t_ctx: float) -> dict:
    """Compute strictly causal 73-dim feature vector (61 summary features + 12 score gradients)."""
    device = theta_global.device
    dtype = theta_global.dtype
    th_var = theta_global.clone().detach().to(device=device, dtype=dtype).requires_grad_(True)
    r_ctx = eval_sequence_ll(seq, th_var, 1e-5, t_ctx, use_stai=True)
    grad = torch.autograd.grad(r_ctx["ll_total"], th_var, create_graph=False)[0].detach().cpu().numpy()
    lam_ctx = float(r_ctx["lambda_obs"].item())
    n_ctx = int(r_ctx["n_tgt"])
    score_12 = np.arcsinh(np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0) / math.sqrt(n_ctx + 4.0))
    feat_base, geom = extract_causal_context_features(
        seq, t_ctx, theta_global.detach().cpu().numpy(), lam_ctx, n_ctx
    )
    feat_full = np.concatenate([feat_base, score_12], axis=0)
    return {
        "feat": feat_full.astype(np.float64),
        "geom": geom,
        "n_ctx": n_ctx,
        "lam_ctx": lam_ctx,
    }


class QuakeZeroMeanEncoder(nn.Module):
    """Frozen amortized posterior mean predictor mapping causal context to ETAS+STAI shifts."""

    def __init__(
        self,
        in_dim: int,
        hidden: int = 48,
        use_f2b: bool = False,
        dropout: float = 0.15,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.use_f2b = use_f2b
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_theta = nn.Linear(hidden, 12)
        self.skip_theta = nn.Linear(in_dim, 12)
        nn.init.zeros_(self.head_theta.weight)
        nn.init.zeros_(self.head_theta.bias)
        nn.init.zeros_(self.skip_theta.weight)
        nn.init.zeros_(self.skip_theta.bias)

        self.register_buffer(
            "max_shift",
            torch.tensor(
                [2.2, 1.2, 1.4, 2.0, 2.2, 1.2, 1.2, 1.5, 2.2, 1.5, 1.5, 0.7],
                dtype=dtype,
            ),
        )
        if use_f2b:
            self.f2b_base = nn.Parameter(torch.tensor([0.1, -1.5, math.log(0.35), 0.0, 0.0, 0.2], dtype=dtype))
            self.head_f2b = nn.Linear(hidden, 6)
            nn.init.zeros_(self.head_f2b.weight)
            nn.init.zeros_(self.head_f2b.bias)
        else:
            self.f2b_base = None
            self.head_f2b = None

    def forward(self, x_std: torch.Tensor, theta_global: torch.Tensor, geom: Optional[dict] = None):
        x_n = self.norm(x_std)
        h = self.net(x_n)
        raw_d = self.head_theta(h) + self.skip_theta(x_n)
        delta = self.max_shift * torch.tanh(raw_d / self.max_shift)
        theta_seq = theta_global + delta

        f2b_params = None
        if self.use_f2b and geom is not None:
            raw_f = self.f2b_base + 0.8 * torch.tanh(self.head_f2b(h))
            conf = float(geom["aniso_conf"])
            aniso_log = conf * 0.75 * torch.tanh(raw_f[0])
            inv_sx = torch.exp(-aniso_log)
            inv_sy = torch.exp(aniso_log)
            pi_tip = conf * 0.50 * torch.sigmoid(raw_f[1])
            L0 = torch.exp(torch.clamp(raw_f[2], math.log(0.05), math.log(5.0)))
            gamma_L = 0.2 + 1.3 * torch.sigmoid(raw_f[3])
            d_tip_scale = torch.exp(0.8 * torch.tanh(raw_f[4]))
            w_pos = 0.5 + 0.42 * conf * torch.tanh(raw_f[5])
            f2b_params = {
                "ct": torch.tensor(float(geom["strike_cos"]), dtype=theta_seq.dtype, device=theta_seq.device),
                "st": torch.tensor(float(geom["strike_sin"]), dtype=theta_seq.dtype, device=theta_seq.device),
                "inv_sx": inv_sx,
                "inv_sy": inv_sy,
                "pi_tip": pi_tip,
                "L0": L0,
                "gamma_L": gamma_L,
                "d_tip_scale": d_tip_scale,
                "w_pos": w_pos,
            }
        return theta_seq, f2b_params


class QuakeZeroSigmaHead(nn.Module):
    """Frozen amortized diagonal posterior uncertainty head sigma(x_ctx) in (0.01, 0.66)^12."""

    def __init__(self, in_dim: int, hidden: int = 32, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 12),
        )
        nn.init.zeros_(self.net[-1].weight)
        init_b = torch.tensor(
            [-1.5, -2.0, -1.8, -1.8, -1.6, -2.0, -2.0, -2.2, -1.8, -2.0, -2.0, -2.5],
            dtype=dtype,
        )
        with torch.no_grad():
            self.net[-1].bias.copy_(init_b)

    def forward(self, x_std: torch.Tensor) -> torch.Tensor:
        raw = self.net(self.norm(x_std))
        return 0.01 + 0.65 * torch.sigmoid(raw)


def count_quakezero_params(in_dim: int = 73, n_members: int = 3) -> int:
    m = QuakeZeroMeanEncoder(in_dim=in_dim, hidden=48, use_f2b=False)
    s = QuakeZeroSigmaHead(in_dim=in_dim, hidden=32)
    return n_members * sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in s.parameters())


def compute_region_balanced_weights(examples: list[dict]) -> dict[str, float]:
    reg_n: dict[str, int] = {}
    for e in examples:
        reg_n[e["region"]] = reg_n.get(e["region"], 0) + max(e["n_tgt_pre"], 0)
    mean_n = float(np.mean(list(reg_n.values())))
    return {r: mean_n / max(float(n), 1.0) for r, n in reg_n.items()}


@torch.no_grad()
def predict_mean_ensemble(
    models: list[QuakeZeroMeanEncoder],
    x_t: torch.Tensor,
    theta_global: torch.Tensor,
    geom: Optional[dict] = None,
) -> tuple[torch.Tensor, Optional[dict]]:
    thetas, f2bs = [], []
    for m in models:
        th_s, f2b = m(x_t, theta_global, geom=geom)
        thetas.append(th_s)
        if f2b is not None:
            f2bs.append(f2b)
    th_mean = torch.mean(torch.stack(thetas, dim=0), dim=0)
    f2b_mean = None
    if f2bs:
        log_inv_sx = torch.mean(torch.stack([torch.log(f["inv_sx"]) for f in f2bs]))
        f2b_mean = {
            "ct": f2bs[0]["ct"],
            "st": f2bs[0]["st"],
            "inv_sx": torch.exp(log_inv_sx),
            "inv_sy": torch.exp(-log_inv_sx),
            "pi_tip": torch.mean(torch.stack([f["pi_tip"] for f in f2bs])),
            "L0": torch.exp(torch.mean(torch.stack([torch.log(f["L0"]) for f in f2bs]))),
            "gamma_L": torch.mean(torch.stack([f["gamma_L"] for f in f2bs])),
            "d_tip_scale": torch.exp(torch.mean(torch.stack([torch.log(f["d_tip_scale"]) for f in f2bs]))),
            "w_pos": torch.mean(torch.stack([f["w_pos"] for f in f2bs])),
        }
    return th_mean, f2b_mean


def fit_mean_encoder_unbiased(
    train_ex: list[dict],
    val_ex: list[dict],
    theta_global: torch.Tensor,
    use_f2b: bool,
    wd: float,
    seed: int,
    max_epochs: int = 7,
    lr: float = 2e-3,
) -> tuple[QuakeZeroMeanEncoder, np.ndarray, np.ndarray, float, int]:
    device = theta_global.device
    dtype = theta_global.dtype
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr = np.stack([e["feat"] for e in train_ex], axis=0)
    mu_x = np.mean(X_tr, axis=0)
    sd_x = np.std(X_tr, axis=0)
    sd_x = np.where(sd_x < 1e-5, 1.0, sd_x)
    x_tr_gpu = [torch.tensor((e["feat"] - mu_x) / sd_x, device=device, dtype=dtype) for e in train_ex]
    x_va_gpu = [torch.tensor((e["feat"] - mu_x) / sd_x, device=device, dtype=dtype) for e in val_ex]
    reg_w = compute_region_balanced_weights(train_ex)

    model = QuakeZeroMeanEncoder(
        in_dim=X_tr.shape[1], hidden=48, use_f2b=use_f2b, dropout=0.15, dtype=dtype
    ).to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    def eval_val():
        model.eval()
        tot_ll, tot_n = 0.0, 0
        with torch.no_grad():
            for ex, xt in zip(val_ex, x_va_gpu):
                th_s, f2b = model(xt, theta_global, geom=ex["geom"] if use_f2b else None)
                r = eval_sequence_ll(ex["seq"], th_s, ex["t_ctx"], ex["t_end"], use_stai=True, f2b_params=f2b)
                tot_ll += float(r["ll_total"].item())
                tot_n += r["n_tgt"]
        return tot_ll / max(tot_n, 1)

    best_val = eval_val()
    best_ep = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    batch_size = 24
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_ex))
        for b0 in range(0, len(perm), batch_size):
            b_idx = perm[b0:b0 + batch_size]
            opt.zero_grad()
            denom = sum(reg_w[train_ex[int(i)]["region"]] * max(train_ex[int(i)]["n_tgt_pre"], 1) for i in b_idx)
            inv_denom = 1.0 / max(denom, 1.0)
            for idx in b_idx:
                ii = int(idx)
                ex = train_ex[ii]
                th_s, f2b = model(x_tr_gpu[ii], theta_global, geom=ex["geom"] if use_f2b else None)
                r = eval_sequence_ll(ex["seq"], th_s, ex["t_ctx"], ex["t_end"], use_stai=True, f2b_params=f2b)
                loss_i = (-r["ll_total"] * reg_w[ex["region"]]) * inv_denom
                loss_i.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        v_sc = eval_val()
        if v_sc > best_val + 1e-4:
            best_val = v_sc
            best_ep = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 2:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, mu_x, sd_x, best_val, best_ep


def select_wd_ep_inner_loro(all_ex: list[dict], theta_global: torch.Tensor, use_f2b: bool) -> tuple[float, int, float]:
    inner_regs = sorted(list({e["region"] for e in all_ex}))
    groups = [set(inner_regs[i::4]) for i in range(4)]
    wd_grid = [1e-2, 5e-2]
    best_wd, best_ep, best_sc = 2e-2, 3, -1e18
    for wd in wd_grid:
        scs, eps = [], []
        for g_val in groups:
            ex_tr = [e for e in all_ex if e["region"] not in g_val]
            ex_va = [e for e in all_ex if e["region"] in g_val and e["t_ctx"] in (0.25, 1.0)]
            _, _, _, vs, ve = fit_mean_encoder_unbiased(
                ex_tr, ex_va, theta_global, use_f2b=use_f2b, wd=wd, seed=7, max_epochs=6
            )
            scs.append(vs)
            eps.append(ve)
        msc = float(np.mean(scs))
        mep = max(1, int(round(float(np.median(eps)))))
        if msc > best_sc:
            best_sc, best_wd, best_ep = msc, wd, mep
    return best_wd, best_ep, best_sc


def train_one_independent_seed(
    all_ex: list[dict],
    theta_global: torch.Tensor,
    use_f2b: bool,
    wd: float,
    n_epochs: int,
    outer_seed: int,
) -> tuple[list[QuakeZeroMeanEncoder], QuakeZeroSigmaHead, np.ndarray, np.ndarray]:
    """Train one complete independent QuakeZero model (3-member mean ensemble + sigma head)."""
    device = theta_global.device
    dtype = theta_global.dtype
    X_tr = np.stack([e["feat"] for e in all_ex], axis=0)
    mu_x = np.mean(X_tr, axis=0)
    sd_x = np.std(X_tr, axis=0)
    sd_x = np.where(sd_x < 1e-5, 1.0, sd_x)
    x_tr_gpu = [torch.tensor((e["feat"] - mu_x) / sd_x, device=device, dtype=dtype) for e in all_ex]
    reg_w = compute_region_balanced_weights(all_ex)

    inner_seeds = [outer_seed, outer_seed + 11, outer_seed + 22]
    models = []
    batch_size = 24
    lr = 2e-3
    for s_in in inner_seeds:
        torch.manual_seed(s_in)
        np.random.seed(s_in)
        m = QuakeZeroMeanEncoder(
            in_dim=X_tr.shape[1], hidden=48, use_f2b=use_f2b, dropout=0.15, dtype=dtype
        ).to(device=device, dtype=dtype)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=lr * 0.1)
        rng = np.random.default_rng(s_in)
        for _ in range(n_epochs):
            m.train()
            perm = rng.permutation(len(all_ex))
            for b0 in range(0, len(perm), batch_size):
                b_idx = perm[b0:b0 + batch_size]
                opt.zero_grad()
                denom = sum(reg_w[all_ex[int(i)]["region"]] * max(all_ex[int(i)]["n_tgt_pre"], 1) for i in b_idx)
                inv_denom = 1.0 / max(denom, 1.0)
                for idx in b_idx:
                    ii = int(idx)
                    ex = all_ex[ii]
                    th_s, f2b = m(x_tr_gpu[ii], theta_global, geom=ex["geom"] if use_f2b else None)
                    r = eval_sequence_ll(ex["seq"], th_s, ex["t_ctx"], ex["t_end"], use_stai=True, f2b_params=f2b)
                    loss_i = (-r["ll_total"] * reg_w[ex["region"]]) * inv_denom
                    loss_i.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
        m.eval()
        models.append(m)

    h_ex_idx = [i for i, e in enumerate(all_ex) if e["t_ctx"] in (0.25, 1.0)]
    frozen_mu = []
    frozen_f2b = []
    with torch.no_grad():
        for i in h_ex_idx:
            ex = all_ex[i]
            th_m, f2b_m = predict_mean_ensemble(models, x_tr_gpu[i], theta_global, geom=ex["geom"] if use_f2b else None)
            frozen_mu.append(th_m.detach())
            frozen_f2b.append({k: v.detach() for k, v in f2b_m.items()} if f2b_m is not None else None)

    sig_seed = outer_seed + 50
    torch.manual_seed(sig_seed)
    sigma_head = QuakeZeroSigmaHead(in_dim=X_tr.shape[1], hidden=32, dtype=dtype).to(device=device, dtype=dtype)
    opt_s = torch.optim.AdamW(sigma_head.parameters(), lr=1.2e-2, weight_decay=2e-2)
    rng_s = np.random.default_rng(sig_seed)
    n_draws_tr = 8

    for _ in range(4):
        sigma_head.train()
        perm = rng_s.permutation(len(h_ex_idx))
        for b0 in range(0, len(perm), 20):
            b_sub = perm[b0:b0 + 20]
            opt_s.zero_grad()
            denom = sum(
                reg_w[all_ex[h_ex_idx[int(k)]]["region"]] * max(all_ex[h_ex_idx[int(k)]]["n_tgt_pre"], 1)
                for k in b_sub
            )
            inv_denom = 1.0 / max(denom, 1.0)
            for k in b_sub:
                kk = int(k)
                orig_i = h_ex_idx[kk]
                ex = all_ex[orig_i]
                th_m = frozen_mu[kk]
                f2b_m = frozen_f2b[kk]
                sig = sigma_head(x_tr_gpu[orig_i])
                z_half = torch.randn((n_draws_tr // 2, 12), device=device, dtype=dtype)
                z_all = torch.cat([z_half, -z_half], dim=0)
                lls = []
                for d in range(n_draws_tr):
                    th_d = th_m + torch.clamp(sig * z_all[d], -2.0, 2.0)
                    r = eval_sequence_ll(ex["seq"], th_d, ex["t_ctx"], ex["t_end"], use_stai=True, f2b_params=f2b_m)
                    lls.append(r["ll_total"])
                ll_pred = torch.logsumexp(torch.stack(lls), dim=0) - math.log(float(n_draws_tr))
                loss_k = (-ll_pred * reg_w[ex["region"]]) * inv_denom + 1e-3 * torch.mean(sig ** 2) / len(b_sub)
                loss_k.backward()
            torch.nn.utils.clip_grad_norm_(sigma_head.parameters(), 2.0)
            opt_s.step()

    sigma_head.eval()
    return models, sigma_head, mu_x, sd_x


@torch.no_grad()
def eval_amortized_npe_predictive(
    seq: dict,
    th_mean: torch.Tensor,
    sig_vec: torch.Tensor,
    f2b_pred: Optional[dict],
    t_start: float,
    t_end: float,
    n_draws: int = 16,
    seed: int = 123,
    use_stai: bool = True,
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
        r = eval_sequence_ll(seq, th_k, t_start, t_end, use_stai=use_stai, f2b_params=f2b_pred)
        lls_tot.append(float(r["ll_total"].item()))
        lls_t.append(float(r["ll_time"].item()))
        lls_s.append(float(r["ll_space"].item()))
        lls_m.append(float(r["ll_mag"].item()))
        lam_list.append(float(r["lambda_obs"].item()))
        n_tgt = r["n_tgt"]

    def _mlse(vals: list[float]) -> float:
        a = np.asarray(vals, dtype=np.float64)
        m = float(np.max(a))
        return m + math.log(float(np.mean(np.exp(a - m))))

    return {
        "ll_total": _mlse(lls_tot),
        "ll_time": _mlse(lls_t),
        "ll_space": _mlse(lls_s),
        "ll_mag": _mlse(lls_m),
        "lambda_obs": float(np.mean(lam_list)),
        "n_tgt": n_tgt,
    }


def benchmark_inference_latency(
    models: list[QuakeZeroMeanEncoder],
    sig_head: QuakeZeroSigmaHead,
    in_dim: int,
    theta_global: torch.Tensor,
) -> dict:
    device = theta_global.device
    dtype = theta_global.dtype
    x_gpu = torch.randn(in_dim, device=device, dtype=dtype)
    res: dict = {}
    if torch.cuda.is_available() and device.type == "cuda":
        for _ in range(20):
            _ = predict_mean_ensemble(models, x_gpu, theta_global, geom=None)
            _ = sig_head(x_gpu)
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = predict_mean_ensemble(models, x_gpu, theta_global, geom=None)
            _ = sig_head(x_gpu)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        res["gpu_batch1_ms"] = {
            "median": round(float(np.median(times_ms)), 4),
            "p95": round(float(np.percentile(times_ms, 95)), 4),
            "p99": round(float(np.percentile(times_ms, 99)), 4),
        }

    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    m_cpu = [
        QuakeZeroMeanEncoder(in_dim=in_dim, hidden=48, use_f2b=False, dropout=0.0, dtype=torch.float32)
        .to(device="cpu", dtype=torch.float32)
        .eval()
        for _ in range(len(models))
    ]
    for mc, mg in zip(m_cpu, models):
        mc.load_state_dict({k: v.detach().cpu().float() for k, v in mg.state_dict().items()})
    s_cpu = QuakeZeroSigmaHead(in_dim=in_dim, hidden=32, dtype=torch.float32).to(device="cpu", dtype=torch.float32).eval()
    s_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in sig_head.state_dict().items()})
    x_cpu = torch.randn(in_dim, dtype=torch.float32)
    th_cpu = theta_global.detach().cpu().float()
    with torch.no_grad():
        for _ in range(30):
            _ = predict_mean_ensemble(m_cpu, x_cpu, th_cpu, geom=None)
            _ = s_cpu(x_cpu)
        times_cpu = []
        for _ in range(300):
            t0 = time.perf_counter()
            _ = predict_mean_ensemble(m_cpu, x_cpu, th_cpu, geom=None)
            _ = s_cpu(x_cpu)
            times_cpu.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_thr)
    res["cpu_1thread_batch1_ms"] = {
        "median": round(float(np.median(times_cpu)), 4),
        "p95": round(float(np.percentile(times_cpu, 95)), 4),
        "p99": round(float(np.percentile(times_cpu, 99)), 4),
    }
    return res


def benchmark_end_to_end_latency(
    models: list[QuakeZeroMeanEncoder],
    sig_head: QuakeZeroSigmaHead,
    seq: dict,
    t_ctx: float,
    theta_global: torch.Tensor,
    mu_x: np.ndarray,
    sd_x: np.ndarray,
    n_repeats: int = 40,
) -> dict:
    """Measure true 1-thread CPU end-to-end latency (causal feature + score gradient + MLP pass)."""
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    in_dim = len(mu_x)
    m_cpu = [
        QuakeZeroMeanEncoder(in_dim=in_dim, hidden=48, use_f2b=False, dropout=0.0, dtype=torch.float32)
        .to(device="cpu", dtype=torch.float32)
        .eval()
        for _ in range(len(models))
    ]
    for mc, mg in zip(m_cpu, models):
        mc.load_state_dict({k: v.detach().cpu().float() for k, v in mg.state_dict().items()})
    s_cpu = QuakeZeroSigmaHead(in_dim=in_dim, hidden=32, dtype=torch.float32).to(device="cpu", dtype=torch.float32).eval()
    s_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in sig_head.state_dict().items()})

    # Move sequence tensors to CPU float64 for compute_causal_ctx_bundle parity
    seq_cpu = {}
    for k, v in seq.items():
        if isinstance(v, torch.Tensor):
            seq_cpu[k] = v.detach().cpu()
        else:
            seq_cpu[k] = v
    th_f64 = theta_global.detach().cpu().double()
    th_f32 = theta_global.detach().cpu().float()
    mu_np = np.asarray(mu_x, dtype=np.float32)
    sd_np = np.asarray(sd_x, dtype=np.float32)

    # Warmup
    for _ in range(5):
        b = compute_causal_ctx_bundle(seq_cpu, th_f64, t_ctx)
        x_in = torch.tensor((b["feat"].astype(np.float32) - mu_np) / sd_np, dtype=torch.float32)
        with torch.no_grad():
            _ = predict_mean_ensemble(m_cpu, x_in, th_f32, geom=None)
            _ = s_cpu(x_in)

    t_feat, t_mlp, t_tot = [], [], []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        b = compute_causal_ctx_bundle(seq_cpu, th_f64, t_ctx)
        t1 = time.perf_counter()
        x_in = torch.tensor((b["feat"].astype(np.float32) - mu_np) / sd_np, dtype=torch.float32)
        with torch.no_grad():
            _ = predict_mean_ensemble(m_cpu, x_in, th_f32, geom=None)
            _ = s_cpu(x_in)
        t2 = time.perf_counter()
        t_feat.append((t1 - t0) * 1000.0)
        t_mlp.append((t2 - t1) * 1000.0)
        t_tot.append((t2 - t0) * 1000.0)

    torch.set_num_threads(prev_thr)
    n_ctx_ev = int(np.sum((seq["t_days_np"] >= 0.0) & (seq["t_days_np"] < t_ctx)))
    return {
        "n_ctx_events": n_ctx_ev,
        "feature_and_scoregrad_ms": {
            "median": round(float(np.median(t_feat)), 4),
            "p95": round(float(np.percentile(t_feat, 95)), 4),
        },
        "mlp_only_ms": {
            "median": round(float(np.median(t_mlp)), 4),
            "p95": round(float(np.percentile(t_mlp, 95)), 4),
        },
        "end_to_end_ms": {
            "median": round(float(np.median(t_tot)), 4),
            "p95": round(float(np.percentile(t_tot, 95)), 4),
            "p99": round(float(np.percentile(t_tot, 99)), 4),
        },
    }
