"""Statistical tests, paired cluster bootstraps, LSO sensitivity, and Decimal formatting."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import itertools
import math

import numpy as np


def fmt_dec(val: float, places: int = 4, signed: bool = False) -> str:
    """Deterministic Decimal ROUND_HALF_UP formatter (avoids float round-half-to-even drift)."""
    q = Decimal("1" if places == 0 else "0." + "0" * (places - 1) + "1")
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d:f}"
    if signed and d > 0:
        return "+" + s
    return s


def sequence_cluster_bootstrap(
    recs_cand: list[dict],
    recs_base: list[dict],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    map_c = {r["seq_id"]: r for r in recs_cand}
    map_b = {r["seq_id"]: r for r in recs_base}
    common = sorted(list(set(map_c.keys()) & set(map_b.keys())))

    dll = np.array([map_c[k]["ll_total"] - map_b[k]["ll_total"] for k in common], dtype=np.float64)
    dt = np.array([map_c[k]["ll_time"] - map_b[k]["ll_time"] for k in common], dtype=np.float64)
    ds = np.array([map_c[k]["ll_space"] - map_b[k]["ll_space"] for k in common], dtype=np.float64)
    dm = np.array([map_c[k]["ll_mag"] - map_b[k]["ll_mag"] for k in common], dtype=np.float64)
    nt = np.array([map_c[k]["n_tgt"] for k in common], dtype=np.float64)
    regs = np.array([map_c[k]["region"] for k in common])
    uniq_regs = sorted(list(set(regs.tolist())))

    tot_n = float(np.sum(nt))
    obs_pooled = float(np.sum(dll) / max(tot_n, 1.0))
    obs_t = float(np.sum(dt) / max(tot_n, 1.0))
    obs_s = float(np.sum(ds) / max(tot_n, 1.0))
    obs_m = float(np.sum(dm) / max(tot_n, 1.0))
    seq_wins = int(np.sum(dll > 0.0))

    per_reg = {}
    lso_mask = np.ones(len(common), dtype=bool)
    for r in uniq_regs:
        rm = regs == r
        rn = float(np.sum(nt[rm]))
        r_dll = float(np.sum(dll[rm]) / max(rn, 1.0))
        per_reg[r] = {
            "dLL": r_dll,
            "dTime": float(np.sum(dt[rm]) / max(rn, 1.0)),
            "dSpace": float(np.sum(ds[rm]) / max(rn, 1.0)),
            "dMag": float(np.sum(dm[rm]) / max(rn, 1.0)),
            "n_seqs": int(np.sum(rm)),
            "n_tgt": int(rn),
            "seq_wins": int(np.sum(dll[rm] > 0.0)),
            "positive": bool(r_dll > 0.0),
        }
        r_indices = np.where(rm)[0]
        biggest = r_indices[int(np.argmax(nt[r_indices]))]
        lso_mask[biggest] = False

    n_pos_regions = sum(1 for v in per_reg.values() if v["positive"])
    reg_diffs = [per_reg[r]["dLL"] for r in uniq_regs]
    eq_reg_delta = float(np.mean(reg_diffs))
    lso_delta = float(np.sum(dll[lso_mask]) / max(float(np.sum(nt[lso_mask])), 1.0))

    # Exact one-sided region-level sign-flip permutation test (2^R permutations) and sign test
    n_reg = len(reg_diffs)
    if 0 < n_reg <= 16:
        obs_reg_mean = eq_reg_delta
        n_ge = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n_reg):
            m_val = sum(s * d for s, d in zip(signs, reg_diffs)) / n_reg
            if m_val >= obs_reg_mean - 1e-12:
                n_ge += 1
        region_sign_flip_p = float(n_ge / (2 ** n_reg))
        region_sign_test_p = float(
            sum(math.comb(n_reg, k) for k in range(n_pos_regions, n_reg + 1)) / (2 ** n_reg)
        )
    else:
        region_sign_flip_p = float("nan")
        region_sign_test_p = float("nan")

    # Per-sequence dLL percentiles (p05, p50, p95) on sequences with n_tgt >= 1
    active_m = nt >= 1
    per_seq_dll = dll[active_m] / nt[active_m]

    rng = np.random.default_rng(seed)
    boot_pooled = np.empty(n_boot, dtype=np.float64)
    boot_eqreg = np.empty(n_boot, dtype=np.float64)
    reg_idx_lists = [np.where(regs == r)[0] for r in uniq_regs]

    for b in range(n_boot):
        chosen = np.concatenate([rng.choice(idx_l, size=len(idx_l), replace=True) for idx_l in reg_idx_lists])
        bn = float(np.sum(nt[chosen]))
        boot_pooled[b] = float(np.sum(dll[chosen]) / max(bn, 1.0))
        r_vals = []
        for idx_l in reg_idx_lists:
            c_r = rng.choice(idx_l, size=len(idx_l), replace=True)
            r_vals.append(float(np.sum(dll[c_r]) / max(float(np.sum(nt[c_r])), 1.0)))
        boot_eqreg[b] = float(np.mean(r_vals))

    return {
        "pooled_dLL": obs_pooled,
        "pooled_dTime": obs_t,
        "pooled_dSpace": obs_s,
        "pooled_dMag": obs_m,
        "pooled_ci95": [float(np.percentile(boot_pooled, 2.5)), float(np.percentile(boot_pooled, 97.5))],
        "p_one_sided": float((np.sum(boot_pooled <= 0.0) + 1) / (n_boot + 1)),
        "eq_reg_dLL": eq_reg_delta,
        "eq_reg_ci95": [float(np.percentile(boot_eqreg, 2.5)), float(np.percentile(boot_eqreg, 97.5))],
        "eq_reg_p": float((np.sum(boot_eqreg <= 0.0) + 1) / (n_boot + 1)),
        "region_sign_flip_p": region_sign_flip_p,
        "region_sign_test_p": region_sign_test_p,
        "lso_dLL": lso_delta,
        "seq_wins": seq_wins,
        "n_seqs": len(common),
        "n_pos_regions": n_pos_regions,
        "n_regions": len(uniq_regs),
        "per_seq_p05": float(np.percentile(per_seq_dll, 5)) if len(per_seq_dll) else 0.0,
        "per_seq_p50": float(np.percentile(per_seq_dll, 50)) if len(per_seq_dll) else 0.0,
        "per_seq_p95": float(np.percentile(per_seq_dll, 95)) if len(per_seq_dll) else 0.0,
        "per_region": per_reg,
    }


def csep_cluster_bootstrap(
    csep_per_seq: list[dict],
    horizon: str,
    arm_cand: str,
    arm_base: str,
    n_boot: int = 2000,
    seed: int = 2027,
    metric: str = "pass_rate_4",
    grid_key: str | None = None,
) -> dict:
    def _val(rec: dict) -> float:
        g = rec[grid_key] if (grid_key is not None and grid_key in rec) else rec
        if metric == "all4_pass":
            return 1.0 if (bool(g["N_pass"]) and bool(g["S_pass"]) and bool(g["M_pass"]) and bool(g["L_pass"])) else 0.0
        return float(g[metric])

    map_c = {o["seq_id"]: o for o in csep_per_seq if o["horizon"] == horizon and o["arm"] == arm_cand}
    map_b = {o["seq_id"]: o for o in csep_per_seq if o["horizon"] == horizon and o["arm"] == arm_base}
    common = sorted(list(set(map_c.keys()) & set(map_b.keys())))
    diffs = np.array([(_val(map_c[k]) - _val(map_b[k])) * 100.0 for k in common], dtype=np.float64)
    regs = np.array([map_c[k]["region"] for k in common])
    uniq_regs = sorted(list(set(regs.tolist())))
    reg_idx_lists = [np.where(regs == r)[0] for r in uniq_regs]

    obs_diff_pp = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = np.concatenate([rng.choice(idx_l, size=len(idx_l), replace=True) for idx_l in reg_idx_lists])
        boot[b] = float(np.mean(diffs[chosen]))

    return {
        "diff_pp": round(obs_diff_pp, 2),
        "ci95_pp": [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)],
        "p_one_sided": float((np.sum(boot <= 0.0) + 1) / (n_boot + 1)),
    }
