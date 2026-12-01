# Secure cooperative relaying: a reproducible secrecy benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24710614.svg)](https://doi.org/10.5281/zenodo.24710614)

Code and data for

> M. A. Salem, H. T. M. Duhair, M. Mat Ibrahim, K. Alsaih, A. M. A. A. Elngar,
> *Secure Cooperative Relaying for 5G and Beyond: A Reproducible Secrecy Benchmark
> and Recent Advances*, manuscript submitted to *Computer Networks* (Elsevier).

The repository regenerates every result figure and table of Section 4 and Appendix A
of the article (Figs. 4–10 and 12, Tables 4 and 5); `make_figures.py` also draws the
schematic Figs. 1–3 and 11.

Repository: https://github.com/EngHatem97/secure-relaying-benchmark  
Archived version: Zenodo, doi: [10.5281/zenodo.24710614](https://doi.org/10.5281/zenodo.24710614)

## Requirements

Python 3.10+, `numpy`, `scipy`, `matplotlib` (see `requirements.txt`).

## Usage

```bash
python3 secrecy_benchmark.py        # fixed jamming fraction, validation, RSI/rho/eavesdropper sweeps
python3 extensions.py               # adaptive jamming, per-frame energy, outdated CSI, HD-AF validation
python3 make_figures.py             # writes figures/*.pdf and figures/*.png
python3 secrecy_benchmark.py --quick && python3 extensions.py --quick   # fast smoke test
```

`secrecy_benchmark.py` takes about 2 min and `extensions.py` about 15 min on two cores
with 10^6 realizations per point. Outputs are written to `results/results.json` and
`results/results_ext.json` (all sweeps with 95% confidence intervals, the selected
jamming fractions, geometry, and configuration).

## Schemes

| Label | Description |
|---|---|
| HD-AF | one-way half-duplex AF relaying, one fixed relay |
| HD-DAJ | HD-AF with destination-assisted jamming in phase 1 |
| FD-DAJ | full-duplex AF relay with residual self-interference (RSI) and a full-duplex jamming destination |
| HD-RS | HD-AF with best-relay selection among K = 5 candidates |
| HD-RS-DAJ | HD-RS with destination-assisted jamming |

`-conv` variants select the relay without eavesdropper CSI (maximum destination SNR);
`FD-DAJ-ideal` uses beta = −130 dB.

## Key assumptions (all editable in `Config`)

* 3.5 GHz, 10 MHz bandwidth, 10 dB noise figure (noise power −94 dBm).
* Log-distance path loss referenced to free space at 1 m (43.3 dB); exponent 2.2 (LoS relay links), 3.4 (NLoS eavesdropper links).
* Rician K = 6 dB on S–R and R–D (reciprocal D–R); Nakagami m = 2 on S–E, R–E, D–E; S–D link blocked.
* The eavesdropper overhears both phases and combines them by MRC, treating jamming as noise.
* Power budget P_S + P_R + P_J = P_T, P_J = rho_J P_T, P_S = P_R (equal instantaneous power);
  per-frame energy normalization doubles the HD powers (P_S + P_R + P_J = 2 P_T).
* Jamming fraction: adaptive (grid 0:0.025:0.6, chosen on an independent pilot sample of
  2x10^5 realizations, seed 7777, then evaluated on the main sample) or fixed at 0.15.
* RSI power beta·P_tx with beta = −110 dB (practical) or −130 dB (near ideal).
* Secrecy rate [k·log2(1+g_D) − k·log2(1+g_E)]^+, k = 1/2 (HD) or 1 (FD); R_s = 0.5 bit/s/Hz.
* Outdated CSI: h_hat = rho_c·h + sqrt(1 − rho_c^2)·w on the scattered components; relay gain and
  relay selection use h_hat.
* Main seed 2026; common random numbers across each sweep.

## Validation

* `secrecy_benchmark.validation()`: single-hop Rayleigh wiretap channel against the closed-form
  ASC and SOP (Appendix A.1, Fig. 12(a)–(b)).
* `extensions.hd_af_rayleigh_validation()`: two-hop HD-AF relaying with an MRC eavesdropper under
  Rayleigh fading against an exact semi-analytical evaluation, and the end-to-end AF outage against
  the closed-form CDF of Hasna and Alouini (Appendix A.2, Fig. 12(c)–(d)).

## Figure files

| Article figure | File in `figures/` |
|---|---|
| Fig. 1 | `fig_wiretap_models` |
| Fig. 2 | `fig_scheme_matrix` |
| Fig. 3 | `fig_system_models` |
| Fig. 4 | `fig_asc_vs_power` |
| Fig. 5 | `fig_sop_vs_power` |
| Fig. 6 | `fig_rsi_sensitivity` |
| Fig. 7 | `fig_jamming_fraction` |
| Fig. 8 | `fig_eve_csi` |
| Fig. 9 | `fig_eve_position` |
| Fig. 10 | `fig_outdated_csi` |
| Fig. 11 | `fig_taxonomy` |
| Fig. 12 | `fig_validation` |

The `eve_sweep` entry of `results/results.json` comes from an earlier configuration with a fixed
jamming fraction and 4x10^5 realizations; Fig. 9 uses `eve_opt` in `results/results_ext.json`.

## License and citation

MIT License (see `LICENSE`). Please cite the article and the Zenodo record (see `CITATION.cff`).
