<div align="center">

# QuakeZero

**Fast Global Aftershock Forecasting via Amortized Bayesian ETAS**

[![Preprint](https://img.shields.io/badge/Preprint-EarthArXiv-blue.svg)](paper/manuscript.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--7995--7655-A6CE39.svg)](https://orcid.org/0009-0007-7995-7655)

</div>

<p align="center">
  <img src="paper/fig_hero_quakezero.png" alt="QuakeZero architecture, eight-region LORO gains, and 1,000-simulation zero-drop CSEP calibration" width="100%">
</p>

## Overview

**QuakeZero** is an amortized Bayesian posterior network for early aftershock forecasting with space--time ETAS and closed-loop short-term aftershock incompleteness (STAI). Given an early mainshock--aftershock catalog ($t < t_{\text{ctx}}$), a frozen 25,488-parameter neural network maps 61 scale-free causal catalog summaries and 12 global-prior score gradients to a diagonal Gaussian posterior $\mathcal{N}(\mu(x), \operatorname{diag}(\sigma(x)^2))$ over all 12 physical ETAS+STAI parameters, using zero geographic coordinates, zero region identifiers, and zero test-time optimization.

On a single CPU thread (same-host Threadripper benchmark), end-to-end inference runs in **10.7--39.7 ms** (35--44x faster than 24-iteration and 48--112x faster than converged 200-iteration 11-parameter Laplace Empirical Bayes; 16.9--103.2 ms end-to-end and 0.87--1.06 ms for the neural pass alone on the primary benchmark host).

This repository accompanies the preprint *QuakeZero: Fast Global Aftershock Forecasting via Amortized Bayesian ETAS* ([`paper/manuscript.pdf`](paper/manuscript.pdf)) and provides the `quakezero` Python package, all 249 verified tectonic sequences and 22 volcanic unrest swarms, unit tests, benchmark outputs, and scripts to regenerate all tables, figures, and manuscript artifacts.

---

## Key Results

All evaluations use strict eight-region leave-one-region-out (LORO) cross-validation across 249 non-overlapping mainshock sequences from four FDSN agencies (15,410 target events on 6--72 h; 16,735 on 24 h--7 d; five independent training seeds for QuakeZero and both neural point-process models). Post-hoc additions are explicitly labelled **POST-HOC**.

### Summary of Findings and Boundaries

- **Out-of-region log-likelihood (6--72 h and 24 h--7 d):** At 6--72 h, QuakeZero beats fixed-$\beta$ 7-parameter Laplace EB by `+0.0950` nats/event (`8/8` regions, one-sided `p_boot = 0.0005`, exact region sign-flip `p_flip = 0.0039`) and beats a marginalized global prior by `+0.0978` (`8/8`, `p_flip = 0.0039`). Against post-hoc converged 11-parameter empirical-prior Laplace EB (`EB11_emp`), the pooled margin narrows to `+0.0322` at 6--72 h (`7/8`, `p_boot = 0.0395`, 95% CI `[-0.0042, +0.0709]` touching zero, `p_flip = 0.0898`) and `+0.0211` at 24 h--7 d (`5/8`, `p_boot = 0.1319`, `p_flip = 0.1055`); on the 1--72 h operational curve, no cutoff survives six-cutoff Holm correction (`p_Holm >= 0.1499`).
- **Branching Neural TPP comparison:** A post-hoc 5-seed Branching-Kernel Neural TPP (28,731 parameters) conditions 2.0--2.2x faster on CPU (`4.84--18.00 ms` same-host; `4.12--15.99 ms` on its training host, excluding forecast rollout), beats QuakeZero at 1 h (`-0.0461` nats/event, 95% CI `[-0.0680, -0.0241]`, `7/8` regions), and ties from 3 h to 72 h. In paired 1,000-simulation CSEP rollouts, however, it underpredicts major cascades (`0.68x / 0.61x` vs. paired QuakeZero's `0.90x / 0.91x`) and trails QuakeZero at finer 10 km (`30x30`) resolution (`+4.4 pp` All-4 nominally at 6--72 h, unadjusted `p = 0.044`; `+7.6 pp` at 24 h--7 d, `p = 0.008`).
- **1,000-simulation CSEP calibration, evaluation criteria, and EB blowup controls:** On primary 1,000-simulation zero-drop CSEP (`12x12`, 25 km grid), five-seed QuakeZero achieves `92.17% / 92.87%` mean sub-test pass rate (`79.1% / 78.3%` All-4), `1.11x / 1.07x` summed counts (`1.35x / 1.29x` active median; `0.89x / 0.91x` large cascades), and `41.9% / 23.3%` mildly supercritical (`BR >= 1`) draws. Our internally frozen evaluation criteria (`results/evaluation_criteria.json`, not externally registered; evaluated by `scripts/evaluate_benchmark.py`) return **`KILL`** because the secondary 24 h--7 d CSEP criterion (G2) trails 8-parameter Laplace EB by `-0.10 pp` on unweighted mean pass rate (`+0.0727` nats vs. the `+0.08` cutoff, within ~1/996 Monte Carlo sub-test noise), despite 8-parameter EB generating `8.21x` summed (`16.32x` active-median) counts and 1,217 runaways. Under the initial v1 CSEP simulator (`results/csep_v1_baseline.json`), G2 originally passed (`+4.42 pp`), flipping after simulator alignment (`results/csep_v2_corrected.json`). On paired POST-HOC CSEP controls (`results/eb_covariance_controls.json`), converged `EB11_emp` still inflates counts when its Laplace SD is capped at `0.66` (`8.51x / 7.41x`), when paired with QuakeZero's exact per-sequence $\sigma$ (`7.98x / 7.19x`, All-4 `59.4% / 58.2%`), and even at zero covariance (`7.37x / 6.24x`, All-4 `45.4% / 52.6%`, `81.9% / 79.5%` supercritical MAPs with `0` runaways), isolating early-burst MAP bias as the primary cause of online EB blowups. Hard subcritical projection of `EB11_emp` ties paired QuakeZero on All-4 (`77.5% / 79.9%` vs. `78.7% / 79.9%`) at the cost of underpredicting major cascades (`0.52x / 0.71x` vs. `0.90x / 0.91x`) and 48--112x slower CPU runtime.
- **Physical boundaries:** On 22 volcanic unrest swarms (zero volcanic training data), tectonic-trained QuakeZero transfers positively over global priors at 24 h--7 d (`+0.328` vs. `-0.045` Global MLE and `+0.242` Global Marginalized), while trailing global priors at 6--72 h and local EB at 24 h--7 d on spatial log-likelihood.

### Joint Log-Likelihood and 1,000-Simulation Zero-Drop CSEP (`12x12` Grid, 25 km Cells)

| Model | 6--72 h LL | 24 h--7 d LL | 6--72 h CSEP Mean / All-4 (%) | 24 h--7 d CSEP Mean / All-4 (%) | Sum / Act-Med Counts | Sup. (`BR>=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global MLE (ETAS+STAI) | `-3.7876` | `-4.4454` | `87.65 / 61.8` | `87.85 / 59.8` | `1.08x / 2.04x` ; `1.76x / 3.06x` | `100.0% / 100.0%` |
| Global Marginalized Prior | `-3.6501` | `-4.2842` | `92.17 / 73.1` | `91.77 / 71.1` | `3.36x / 7.10x` ; `5.01x / 13.98x` | `94.8% / 94.7%` |
| Online EB 8-param (MAP) | `-3.7470` | `-4.2878` | `83.23 / 45.4` | `86.45 / 56.6` | `6.84x / 5.26x` ; `5.60x / 4.11x` | `89.2% / 53.4%` |
| Online EB 8-param (Laplace) | `-3.6836` | `-4.2494` | `88.05 / 61.0` | `92.97 / 75.1` | `8.47x / 12.56x` ; `8.21x / 16.32x` | `78.2% / 61.6%` |
| Online EB 7-param (Fixed-$\beta$) | `-3.6474` | `-4.2344` | `87.05 / 58.2` | `89.96 / 64.7` | `7.87x / 10.77x` ; `7.62x / 13.72x` | `76.4% / 63.9%` |
| Online EB 11-param (POST-HOC Conv.) | `-3.5846` | `-4.1979` | `91.47 / 70.3` | `90.36 / 64.3` | `8.50x / 17.41x` ; `7.46x / 13.00x` | `75.9% / 74.8%` |
| Online EB 11-param (POST-HOC SD cap $\le 0.66$) | `-3.5862` | `-4.2001` | `90.46 / 68.3` | `90.36 / 67.1` | `8.51x / 16.38x` ; `7.41x / 12.46x` | `76.1% / 75.3%` |
| Online EB 11-param (POST-HOC MAP, $\sigma = 0$) | --- | --- | `81.73 / 45.4` | `84.74 / 52.6` | `7.37x / 4.98x` ; `6.24x / 4.65x` | `81.9% / 79.5%` |
| Online EB 11-param (POST-HOC MAP + QZ $\sigma$) | --- | --- | `86.45 / 59.4` | `87.75 / 58.2` | `7.98x / 10.65x` ; `7.19x / 11.61x` | `79.3% / 75.1%` |
| Online EB 11-param (POST-HOC Subcrit.) | --- | --- | `92.07 / 77.5` | `93.37 / 79.9` | `0.65x / 1.12x` ; `0.84x / 1.34x` | `0.0% / 0.0%` |
| Neural TPP (3-anchor spatial, 5-seed) | `-4.5423 ± 0.0104` | `-5.2653 ± 0.0091` | `89.16 / 71.5` | `88.05 / 70.3` | `0.78x / 1.14x` ; `0.67x / 0.93x` | --- |
| Neural TPP (Branching, POST-HOC 5-Mix) | `-3.5519 ± 0.0070` | `-4.1840 ± 0.0066` | `91.57 / 75.5` | `91.47 / 76.7` | `0.80x / 1.04x` ; `0.70x / 0.95x` | --- |
| Permuted-Context Null (5-seed) | `-3.6930` | `-4.2873` | --- | --- | --- | --- |
| QuakeZero + Anisotropic Tip (3-seed abl.) | `-3.5562 ± 0.0036` | `-4.1763 ± 0.0025` | `91.16 / 76.7` | `92.87 / 78.3` | `1.06x / 1.18x` ; `1.02x / 1.21x` | `41.1% / 23.6%` |
| **QuakeZero (5-seed mean / mixture)** | **`-3.5523 ± 0.0038`** | **`-4.1768 ± 0.0048`** | **`92.17 / 79.1`** | **`92.87 / 78.3`** | **`1.11x / 1.35x` ; `1.07x / 1.29x`** | **`41.9% / 23.3%`** |
| *Regional Oracle MLE (in-region 5-fold)* | *`-3.6210`* | *`-4.2439`* | --- | --- | --- | --- |

### Operational Early-Hour Trajectory (Next 72 h Window, 8 Regions)

| Model | `1 h` | `3 h` | `6 h` | `12 h` | `24 h` | `72 h` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global MLE (ETAS+STAI) | `-3.5958` | `-3.7175` | `-3.8372` | `-3.9921` | `-4.0367` | `-4.8641` |
| Global Marginalized Prior | `-3.4557` | `-3.5784` | `-3.6974` | `-3.8483` | `-3.8807` | `-4.7063` |
| Online EB 7-param (Fixed-$\beta$) | `-3.4780` | `-3.5946` | `-3.6919` | `-3.7950` | `-3.8178` | `-4.6022` |
| Online EB 11-param (POST-HOC Conv.) | `-3.4028` | `-3.5172` | `-3.6334` | `-3.7729` | `-3.7853` | `-4.5813` |
| Neural TPP (3-anchor spatial, 5-seed) | `-4.2379` | `-4.4339` | `-4.5954` | `-4.7945` | `-4.8768` | `-5.6432` |
| Neural TPP (Branching, POST-HOC 5-seed) | `-3.3331` | `-3.4725` | `-3.5971` | `-3.7516` | `-3.7816` | `-4.5864` |
| **QuakeZero (5-seed mean)** | **`-3.3792`** | **`-3.4864`** | **`-3.5982`** | **`-3.7509`** | **`-3.7841`** | **`-4.5757`** |
| *QZ minus EB11 conv. (95% CI)* | *`+0.0236` `[+0.0002, +0.0511]`* | *`+0.0308` `[-0.0002, +0.0664]`* | *`+0.0353` `[-0.0002, +0.0729]`* | *`+0.0220` `[-0.0216, +0.0644]`* | *`+0.0012` `[-0.0450, +0.0542]`* | *`+0.0056` `[-0.0447, +0.0595]`* |
| *One-sided `p_boot` / `p_flip` / `p_Holm` (vs. EB11)* | *`0.0250 / 0.0703 / 0.1499`* | *`0.0260 / 0.0586 / 0.1499`* | *`0.0270 / 0.0742 / 0.1499`* | *`0.1539 / 0.2383 / 0.4618`* | *`0.4478 / 0.3672 / 0.7536`* | *`0.3768 / 0.3867 / 0.7536`* |
| *QZ minus Branch. TPP (95% CI)* | *`-0.0461` `[-0.0680, -0.0241]`* | *`-0.0138` `[-0.0349, +0.0048]`* | *`-0.0010` `[-0.0233, +0.0168]`* | *`+0.0007` `[-0.0233, +0.0206]`* | *`-0.0024` `[-0.0404, +0.0270]`* | *`+0.0106` `[-0.0380, +0.0569]`* |
| *One-sided `p_boot` / `p_flip` (QZ > Branch. TPP)* | *`1.0000 / 0.9961`* | *`0.9135 / 0.9570`* | *`0.5447 / 0.8711`* | *`0.4943 / 0.8047`* | *`0.5292 / 0.7305`* | *`0.3038 / 0.4570`* |

---

## Installation and Quickstart

Requires Python 3.10+, PyTorch 2.1+, NumPy, and Matplotlib.

```bash
# 1. Create a virtual environment and install quakezero with test dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run unit tests (causality, quadrature parity, Poisson L/L_sm, sign-flip, SD cap, branching TPP)
pytest -v

# 3. Verify SHA-256 checksums of all 249 bundled public FDSN sequences
python scripts/fetch_catalogs.py --verify-only

# 4. Regenerate benchmark summary JSON, all 10 LaTeX tables, and 4 publication figures
python scripts/evaluate_benchmark.py
python scripts/make_tables.py
python scripts/make_figures.py

# 5. Compile the manuscript PDF (requires pdflatex + bibtex)
cd paper && pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex
```

---

## Dataset Summary

The benchmark comprises 249 independent tectonic mainshock sequences across eight geographically disjoint regions retrieved from public FDSN web services (USGS ComCat, GeoNet NZ, INGV Italy, and EMSC) plus 22 held-out volcanic unrest swarms (Hawaii, Italy, and New Zealand). All tectonic sequences satisfy verified zero forecast-window spatio-temporal overlap (`30 d` / `200 km`) across all 30,876 sequence pairs and zero cross-region overlap within `300 km` and `190 d`.

- **Development cohort (5 regions, 117 sequences):** Southern California, Northern California, New Zealand, Italy, Alaska.
- **Strictly fresh held-out cohort (3 regions, 132 sequences):** Japan (USGS), Chile (EMSC/CSN), Turkey--Aegean (EMSC/KOERI--AFAD).
- **Volcanic out-of-domain stress test (22 swarms):** Kilauea/Mauna Loa (USGS HVO), Etna/Campi Flegrei (INGV), Taupo Volcanic Zone (GeoNet).

---

## Repository Layout

```text
QuakeZero/
├── quakezero/                  # Core Python package
│   ├── etas_core.py            # 32-pole ETAS+STAI likelihood, quadrature checks, clamp audit, 12x12 & 30x30 CSEP, L_sm
│   ├── dataset.py              # Catalog loader, causal pre-mainshock KDE, 61-dim causal summary features
│   ├── baselines.py            # Global MLE/Marg., Omi/Laplace/Fixed-beta/Converged 11-param EB, SD cap, Oracle
│   ├── model.py                # QuakeZero mean encoder, sigma head, inner-LORO CV, end-to-end latency
│   ├── neural_tpp.py           # 3-anchor & Branching-Kernel Neural STPP + vectorized GPU CSEP simulator
│   └── stats.py                # Stratified sequence-cluster bootstrap, exact sign-flip/sign tests, LSO, Decimal formatting
├── scripts/
│   ├── fetch_catalogs.py       # Public FDSN catalog fetcher & SHA-256 verifier
│   ├── train_and_evaluate.py   # Multi-seed QuakeZero & 3-anchor Neural TPP LORO training/evaluation
│   ├── run_csep_primary.py     # Initial v1 5-seed QuakeZero 1,000-sim CSEP runner
│   ├── run_csep_corrected.py   # Aligned fixed-simulator 10-arm CSEP, marginal components, STAI ablation, latency
│   ├── run_csep_paired.py      # Converged 11-param EB, exact 5-seed STAI ablation, paired 12x12/30x30 CSEP
│   ├── run_branching_ntpp.py   # 5-seed Branching-Kernel Neural TPP LORO training & paired CSEP
│   ├── run_eb_controls.py      # Converged EB11 MAP zero-cov & exact-QZ-sigma CSEP + same-host CPU latency
│   ├── run_eb11_converged.py   # Uncapped prior-precision grid & subcritical EB11 update runner
│   ├── evaluate_benchmark.py   # Consolidates all artifacts into results/benchmark_summary.json & evaluates criteria
│   ├── make_tables.py          # Generates all 10 paper/tab_*.tex tables directly from JSON
│   └── make_figures.py         # Generates all 4 paper/fig_*.{pdf,png} figures directly from JSON
├── tests/                      # 16 unit tests (causality, quadrature, parity, CSEP, sign-flip, SD cap, branching TPP)
├── data/                       # 249 verified FDSN tectonic sequences + 22 volcanic swarms + SHA-256 manifests
├── results/                    # Evaluation criteria, bundled results/upstream/ artifacts, and benchmark JSONs
├── paper/                      # Manuscript LaTeX, BibTeX, auto-generated tables/figures, compiled PDF
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

---

## Provenance and Limitations

- **Self-contained reproduction:** All upstream artifacts are bundled under `results/upstream/`, so a fresh clone reproduces `results/benchmark_summary.json` and all 10 `paper/tab_*.tex` tables deterministically via `python scripts/evaluate_benchmark.py && python scripts/make_tables.py`. Both `results/csep_v1_baseline.json` (initial v1 CSEP simulator) and `results/branching_ntpp_v1_csep.json` (superseded v1 branching neural CSEP rollout; per-sequence LL records match v2) are retained unmodified for provenance; `scripts/evaluate_benchmark.py` reads `results/csep_v2_corrected.json` and `results/branching_ntpp_csep.json`.
- **Scope boundaries:** QuakeZero's architecture was developed on five initial regions before freezing three fresh regions (Japan, Chile, Turkey); evaluations use finalized retrospective FDSN catalogs rather than real-time preliminary feeds; total end-to-end CPU latency (`10.7--39.7 ms` same-host; `16.9--103.2 ms` primary host) is dominated by $O(N_{\text{ctx}}^2)$ score-gradient extraction; STAI adds `< 0.0004` nats/event at `t_ctx >= 6 h`; and tectonic-only training underperforms on tighter volcanic spatial clustering without volcanic training sequences or local spatial updating.

## Citation

```bibtex
@article{selberg2026quakezero,
  author  = {Selberg, Kristoffer},
  title   = {QuakeZero: Fast Global Aftershock Forecasting via Amortized Bayesian ETAS},
  journal = {EarthArXiv preprint},
  year    = {2026},
  url     = {https://github.com/krisselberg/QuakeZero}
}
```

## License

Released under the [MIT License](LICENSE).
