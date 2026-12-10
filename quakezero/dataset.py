"""Catalog loader and strictly causal sequence feature extractor for QuakeZero.

All features extracted at forecast cutoff t_ctx use strictly historical events (t < t_ctx)
and contain zero regional identifiers or raw geographic coordinates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_VOLC_DIR = DEFAULT_DATA_DIR / "volcanic"
SEQ_RADIUS_KM = 150.0


def compute_causal_pre_bg_density(
    xy_all: np.ndarray,
    t_days: np.ndarray,
    radius_km: float = SEQ_RADIUS_KM,
    sigma_km: float = 15.0,
    eps_unif: float = 0.30,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Strictly causal spatial background density p_bg(x) estimated from t in [-180 d, 0)."""
    area = math.pi * (radius_km ** 2)
    pre_mask = (t_days >= -180.0) & (t_days < -1e-4)
    pre_xy = xy_all[pre_mask]
    n_pre = len(pre_xy)
    mu_pre_day = max((n_pre + 0.5) / 180.0, 1e-4)

    p_unif = np.full(len(xy_all), 1.0 / area, dtype=np.float64)
    if n_pre < 5:
        return p_unif, mu_pre_day, pre_xy

    eff_sigma = min(sigma_km, 0.25 * radius_km)
    if n_pre > 500:
        idx = np.linspace(0, n_pre - 1, 500, dtype=int)
        centers = pre_xy[idx]
    else:
        centers = pre_xy

    inv_2s2 = 0.5 / (eff_sigma ** 2)
    norm_const = 1.0 / (2.0 * math.pi * eff_sigma ** 2)
    r_c = np.linalg.norm(centers, axis=1)
    ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    ca = np.cos(ang)[None, :]
    sa2 = (np.sin(ang) ** 2)[None, :]
    rad_term = np.sqrt(np.maximum(radius_km ** 2 - (r_c[:, None] ** 2) * sa2, 0.0))
    r_b = np.maximum(-r_c[:, None] * ca + rad_term, 0.0)
    disk_mass = np.mean(1.0 - np.exp(-r_b * r_b * inv_2s2), axis=1)
    disk_mass = np.clip(disk_mass, 0.1, 1.0)

    diff = xy_all[:, None, :] - centers[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    dens_k = norm_const * np.exp(-r2 * inv_2s2) / disk_mass[None, :]
    p_kde = np.mean(dens_k, axis=1)
    p_bg = eps_unif * p_unif + (1.0 - eps_unif) * p_kde
    return p_bg, mu_pre_day, pre_xy


def _load_manifest_sequences(
    data_dir: Path,
    manifest_name: str = "manifest.json",
    max_t_days: float = 10.1,
) -> list[dict]:
    manifest = json.loads((data_dir / manifest_name).read_text())
    default_rad = float(manifest.get("seq_radius_km", SEQ_RADIUS_KM))
    seqs = []
    for rec in manifest["sequences"]:
        npz = np.load(data_dir / rec["npz_file"])
        t_raw = npz["t_days"].astype(np.float64)
        x_raw = npz["x_km"].astype(np.float64)
        y_raw = npz["y_km"].astype(np.float64)
        mag_raw = npz["mag"].astype(np.float64)
        dep_raw = npz["depth_km"].astype(np.float64)

        mc = float(rec["target_mc"])
        rad_km = float(rec.get("radius_km", default_rad))
        r_km = np.hypot(x_raw, y_raw)
        keep = (
            (mag_raw >= mc - 1e-9)
            & (r_km <= rad_km + 1e-6)
            & (t_raw >= -180.0)
            & (t_raw <= max_t_days)
        )

        t_arr = t_raw[keep]
        xy_arr = np.stack([x_raw[keep], y_raw[keep]], axis=1)
        mag_arr = mag_raw[keep]
        dm_arr = np.maximum(mag_arr - mc, 0.0)
        dep_arr = dep_raw[keep]

        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        xy_arr = xy_arr[order]
        mag_arr = mag_arr[order]
        dm_arr = dm_arr[order]
        dep_arr = dep_arr[order]

        for i in range(1, len(t_arr)):
            if t_arr[i] <= t_arr[i - 1]:
                t_arr[i] = t_arr[i - 1] + 1e-7

        p_bg, mu_pre_day, pre_xy = compute_causal_pre_bg_density(xy_arr, t_arr, radius_km=rad_km)

        seqs.append({
            "seq_id": rec["seq_id"],
            "region": rec["region"],
            "agency": rec["agency"],
            "main_time_iso": rec["main_time_iso"],
            "main_mag": float(rec["main_mag"]),
            "main_dm": float(rec["main_mag"] - mc),
            "main_depth_km": float(rec["main_depth_km"]),
            "target_mc": mc,
            "radius_km": rad_km,
            "mu_pre_day": float(mu_pre_day),
            "pre_bg_xy": pre_xy,
            "t_days_np": t_arr,
            "xy_km_np": xy_arr,
            "dm_np": dm_arr,
            "depth_np": dep_arr,
            "p_bg_np": p_bg,
            "t_days": torch.tensor(t_arr, dtype=torch.float64),
            "xy_km": torch.tensor(xy_arr, dtype=torch.float64),
            "dm": torch.tensor(dm_arr, dtype=torch.float64),
            "p_bg": torch.tensor(p_bg, dtype=torch.float64),
            "t_days_csep": t_arr,
        })
    return seqs


def load_all_sequences(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Load the 8-region global mainshock dataset up to t = 10.1 days."""
    return _load_manifest_sequences(Path(data_dir), "manifest.json", max_t_days=10.1)


def load_volcanic_sequences(volc_dir: Path = DEFAULT_VOLC_DIR) -> list[dict]:
    """Load the 22-swarm volcanic unrest stress-test dataset."""
    volc_path = Path(volc_dir)
    if not (volc_path / "volcanic_manifest.json").exists():
        return []
    return _load_manifest_sequences(volc_path, "volcanic_manifest.json", max_t_days=10.1)


def extract_causal_context_features(
    seq: dict,
    t_ctx: float,
    theta_global_np: np.ndarray,
    lambda_global_ctx: float,
    n_obs_ctx: int,
    lambda_global_bins: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """Extract strictly causal, region-agnostic 61-dim physics summary vector at cutoff t_ctx."""
    t = seq["t_days_np"]
    xy = seq["xy_km_np"]
    dm = seq["dm_np"]

    m_pre_180 = (t >= -180.0) & (t < -7.0)
    m_pre_7 = (t >= -7.0) & (t < -1e-5)
    m_pre_1 = (t >= -1.0) & (t < -1e-5)
    n_pre_180 = int(np.sum(m_pre_180))
    n_pre_7 = int(np.sum(m_pre_7))
    n_pre_1 = int(np.sum(m_pre_1))
    rate_bg = (n_pre_180 + 0.5) / 173.0
    rate_7d = (n_pre_7 + 0.1) / 7.0
    foreshock_ratio = math.log((rate_7d + 1e-3) / (rate_bg + 1e-3))
    max_fore_dm = float(np.max(dm[m_pre_7])) if n_pre_7 > 0 else 0.0
    pre_dm_mean = float(np.mean(dm[t < -1e-5])) if np.sum(t < -1e-5) >= 5 else (1.0 / 2.3026)

    main_dm = float(seq["main_dm"])
    main_depth = float(seq["main_depth_km"])
    log_depth = math.log1p(max(main_depth, 0.0))
    log_mu_pre = math.log(max(float(seq["mu_pre_day"]), 1e-4))
    log_t_ctx = math.log(max(t_ctx, 1e-3))

    m_all_ctx = (t >= 0.0) & (t < t_ctx)
    m_aft = (t > 1e-6) & (t < t_ctx)
    t_aft = t[m_aft]
    xy_aft = xy[m_aft]
    dm_aft = dm[m_aft]
    n_aft = len(t_aft)

    s_grid = np.geomspace(1.0 / 7.0, 1440.0, 16)
    if np.sum(m_all_ctx) > 0:
        dt_to_ctx = np.maximum(t_ctx - t[m_all_ctx], 1e-6)
        w_mag = np.exp(np.clip(1.0 * dm[m_all_ctx], 0.0, 8.0))
        omori_unw = np.log1p(np.sum(np.exp(-dt_to_ctx[:, None] * s_grid[None, :]), axis=0))
        omori_mw = np.log1p(np.sum(w_mag[:, None] * np.exp(-dt_to_ctx[:, None] * s_grid[None, :]), axis=0))
    else:
        omori_unw = np.zeros(16, dtype=np.float64)
        omori_mw = np.zeros(16, dtype=np.float64)

    rel_edges = np.array([0.0, 0.05, 0.20, 0.50, 1.0]) * t_ctx
    bin_counts = np.zeros(4, dtype=np.float64)
    bin_small_frac = np.zeros(4, dtype=np.float64)
    bin_mean_dm = np.full(4, pre_dm_mean, dtype=np.float64)
    for b in range(4):
        bm = (t_aft >= rel_edges[b]) & (t_aft < rel_edges[b + 1])
        cnt = int(np.sum(bm))
        bin_counts[b] = math.log1p(cnt)
        if cnt > 0:
            bin_small_frac[b] = float(np.mean(dm_aft[bm] < 0.7))
            bin_mean_dm[b] = float(np.mean(dm_aft[bm]))

    early_late_rate_ratio = math.log(
        (np.sum((t_aft >= 0.5 * t_ctx) & (t_aft < t_ctx)) + 1.0)
        / (np.sum((t_aft > 0.0) & (t_aft < 0.25 * t_ctx)) + 1.0)
    )

    small_mask = dm_aft < 0.6
    large_mask = dm_aft >= 1.2
    n_small = int(np.sum(small_mask))
    n_large = int(np.sum(large_mask))
    t_first_small = float(t_aft[small_mask][0]) / max(t_ctx, 1e-4) if n_small > 0 else 1.5
    t_first_any = float(t_aft[0]) / max(t_ctx, 1e-4) if n_aft > 0 else 1.5
    mean_dm_aft = float(np.mean(dm_aft)) if n_aft > 0 else pre_dm_mean
    dm_shift_early_late = (bin_mean_dm[0] + bin_mean_dm[1]) * 0.5 - (bin_mean_dm[2] + bin_mean_dm[3]) * 0.5
    max_aft_dm = float(np.max(dm_aft)) if n_aft > 0 else 0.0
    sec_main_gap = main_dm - max_aft_dm
    log_large_small_ratio = math.log((n_large + 0.5) / (n_small + 1.0))

    log_n_obs = math.log1p(n_obs_ctx)
    log_lam_glob = math.log1p(max(lambda_global_ctx, 0.0))
    log_rate_surprise = math.log((n_obs_ctx + 1.0) / (max(lambda_global_ctx, 0.0) + 1.0))
    lam_large_exp = max(lambda_global_ctx, 0.0) * math.exp(-2.3026 * 1.0)
    n_large_10 = int(np.sum(dm_aft >= 1.0))
    log_large_surprise = math.log((n_large_10 + 0.5) / (lam_large_exp + 0.5))
    censoring_gap = log_large_surprise - log_rate_surprise

    if n_aft >= 3:
        w_sp = np.exp(np.clip(0.8 * dm_aft, 0.0, 5.0))
        w_sp = w_sp / np.sum(w_sp)
        mu_xy = np.sum(xy_aft * w_sp[:, None], axis=0)
        dxy = xy_aft - mu_xy[None, :]
        cov = (dxy * w_sp[:, None]).T @ dxy + 0.25 * np.eye(2)
        evals, evecs = np.linalg.eigh(cov)
        lam1 = max(float(evals[1]), 0.25)
        lam2 = max(float(evals[0]), 0.25)
        major_vec = evecs[:, 1]
        if float(np.dot(major_vec, mu_xy)) < 0.0:
            major_vec = -major_vec
        strike_cos = float(major_vec[0])
        strike_sin = float(major_vec[1])
        aspect_ratio = math.sqrt(lam1 / lam2)
        ecc = (lam1 - lam2) / (lam1 + lam2)
        rms_r = math.sqrt(float(np.sum(w_sp * np.sum(xy_aft ** 2, axis=1))))
        r_aft = np.linalg.norm(xy_aft, axis=1)
        q25_r = float(np.percentile(r_aft, 25))
        med_r = float(np.percentile(r_aft, 50))
        q75_r = float(np.percentile(r_aft, 75))
        sub_xy = xy_aft[:256] if n_aft > 256 else xy_aft
        dmat = np.linalg.norm(sub_xy[:, None, :] - sub_xy[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 1e9)
        med_nn = float(np.median(np.min(dmat, axis=1)))
        centroid_shift = float(np.linalg.norm(mu_xy))
        aniso_conf = float((n_aft / (n_aft + 12.0)) * np.clip((aspect_ratio - 1.15) / 1.5, 0.0, 1.0))
        cloud_len_km = 2.0 * math.sqrt(lam1)
        unilateral_frac = float(np.clip(centroid_shift / max(cloud_len_km, 2.0), 0.0, 2.0))
        exp_r_main = math.sqrt(0.5 * math.exp(min(10.0, 1.0 * main_dm)))
        log_r_ratio = math.log((med_r + 1.0) / (exp_r_main + 1.0))
    else:
        strike_cos, strike_sin = 1.0, 0.0
        aspect_ratio, ecc = 1.0, 0.0
        rms_r, q25_r, med_r, q75_r, med_nn, centroid_shift = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        aniso_conf = 0.0
        cloud_len_km = 0.0
        unilateral_frac = 0.0
        log_r_ratio = 0.0

    geom = {
        "strike_cos": strike_cos,
        "strike_sin": strike_sin,
        "aspect_ratio": aspect_ratio,
        "ecc": ecc,
        "aniso_conf": aniso_conf,
        "cloud_len_km": cloud_len_km,
        "unilateral_frac": unilateral_frac,
        "n_aft_ctx": n_aft,
    }

    feats = np.concatenate([
        np.array([
            main_dm,
            log_depth,
            log_mu_pre,
            math.log1p(n_pre_7),
            math.log1p(n_pre_1),
            foreshock_ratio,
            max_fore_dm,
            pre_dm_mean,
            log_t_ctx,
            log_n_obs,
            log_lam_glob,
            log_rate_surprise,
            log_large_surprise,
            censoring_gap,
            early_late_rate_ratio,
            t_first_small,
            t_first_any,
            mean_dm_aft,
            dm_shift_early_late,
            max_aft_dm,
            sec_main_gap,
            log_large_small_ratio,
            math.log1p(rms_r),
            math.log1p(q25_r),
            math.log1p(med_r),
            math.log1p(q75_r),
            math.log1p(med_nn),
            math.log1p(centroid_shift),
            unilateral_frac,
            math.log(max(aspect_ratio, 1.0)),
            ecc,
            aniso_conf,
            log_r_ratio,
        ], dtype=np.float64),
        bin_counts,
        bin_small_frac,
        bin_mean_dm,
        omori_unw[::2],
        omori_mw[::2],
    ])
    feats = np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)
    return feats, geom
