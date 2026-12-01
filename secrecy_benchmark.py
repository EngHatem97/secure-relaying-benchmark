#!/usr/bin/env python3
"""
Reproducible secrecy benchmark for cooperative amplify-and-forward (AF) relaying
in a 5G FR1 (3.5 GHz) scenario.

Benchmark schemes
-----------------
HD-AF      : one-way half-duplex (HD) AF relaying through one fixed relay
HD-DAJ     : one-way HD AF relaying with destination-assisted jamming (DAJ)
FD-DAJ     : full-duplex (FD) AF relaying with residual self-interference (RSI)
             and DAJ by a full-duplex destination
HD-RS      : HD AF relaying with best-relay selection among K candidates
HD-RS-DAJ  : HD AF relaying with best-relay selection and DAJ

Modelling assumptions (stated in the manuscript, Section 2)
-----------------------------------------------------------
* Variable-gain (CSI-assisted) AF relays; all nodes single-antenna, except the
  FD relay, which uses separate transmit/receive antennas.
* The direct S-D link is blocked (the reason relaying is needed). A passive
  eavesdropper E overhears BOTH phases: the direct S->E link in phase 1 and the
  relay broadcast in phase 2, and combines them by MRC, treating jamming as
  noise (a strong, conventional eavesdropper).
* DAJ: the destination transmits Gaussian jamming while the source transmits.
  D knows its own jamming and the cascaded channel, so it removes the jamming
  that the relay forwards. E cannot remove it.
* FD: residual self-interference is Gaussian with power beta*P_tx at the node
  that transmits and receives at the same time (relay, and destination in DAJ).
* Total transmit-power budget: P_S + P_R (+ P_J) = P_T, with
  P_J = rho_J * P_T and P_S = P_R = (P_T - P_J)/2.
* Secrecy rate C_s = [ pl*log2(1+g_D) - pl*log2(1+g_E) ]^+, pre-log pl = 1/2
  for HD and 1 for FD. SOP = Pr{C_s < R_s}.
* Channels: Rician (K = 6 dB) on LoS relay links, Nakagami-m (m = 2) on NLoS
  eavesdropper links; log-distance path loss referenced to free space at 1 m.
  The D->R jamming channel equals the R->D channel (TDD reciprocity).

Run:  python3 secrecy_benchmark.py            (all figures + CSV/JSON)
      python3 secrecy_benchmark.py --quick    (fewer samples, for testing)
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

import numpy as np
from scipy.special import exp1

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------


@dataclass
class Config:
    fc_hz: float = 3.5e9                  # carrier frequency
    bandwidth_hz: float = 10e6            # system bandwidth
    noise_figure_db: float = 10.0         # receiver noise figure
    alpha_los: float = 2.2                # path-loss exponent, LoS links
    alpha_nlos: float = 3.4               # path-loss exponent, NLoS links
    rician_k_db: float = 6.0              # Rician K-factor, LoS links
    nakagami_m: float = 2.0               # Nakagami-m parameter, NLoS links
    source: tuple = (0.0, 0.0, 25.0)      # S (m)
    destination: tuple = (600.0, 0.0, 1.5)
    eavesdropper: tuple = (420.0, 80.0, 1.5)
    relays: tuple = ((240.0, -40.0, 10.0),
                     (270.0, 30.0, 10.0),
                     (300.0, -10.0, 10.0),
                     (330.0, 40.0, 10.0),
                     (360.0, -30.0, 10.0))
    fixed_relay: int = 2                  # index of the relay used by single-relay schemes
    rho_j: float = 0.15                   # jamming power fraction
    beta_db: float = -110.0               # residual SI suppression (practical)
    beta_ideal_db: float = -130.0         # near-ideal SI suppression
    rs: float = 0.5                       # target secrecy rate (bit/s/Hz)
    pt_dbm: tuple = tuple(range(-10, 41)) # total transmit power grid
    n_samples: int = 1_000_000            # Monte Carlo realisations per point
    chunk: int = 200_000                  # realisations processed per batch
    seed: int = 2026

    @property
    def noise_w(self) -> float:
        n_dbm = -174.0 + 10 * math.log10(self.bandwidth_hz) + self.noise_figure_db
        return 10 ** ((n_dbm - 30) / 10)

    @property
    def pl0_db(self) -> float:
        lam = 3e8 / self.fc_hz
        return 20 * math.log10(4 * math.pi / lam)  # free-space loss at d0 = 1 m


def dbm_to_w(x):
    return 10 ** ((np.asarray(x, dtype=float) - 30) / 10)


def dist(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def mean_gain(cfg: Config, d: float, los: bool) -> float:
    alpha = cfg.alpha_los if los else cfg.alpha_nlos
    pl_db = cfg.pl0_db + 10 * alpha * math.log10(max(d, 1.0))
    return 10 ** (-pl_db / 10)


# ----------------------------------------------------------------------------
# Fading generators (unit mean power)
# ----------------------------------------------------------------------------


def rician_power(rng, k_db, shape):
    k = 10 ** (k_db / 10)
    los = math.sqrt(k / (k + 1))
    sc = math.sqrt(1 / (2 * (k + 1)))
    h = los + sc * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    return np.abs(h) ** 2


def nakagami_power(rng, m, shape):
    return rng.gamma(shape=m, scale=1.0 / m, size=shape)


def draw_channels(cfg: Config, rng, n: int, eve=None) -> dict:
    """Return channel power gains (path loss x fading) for n realisations."""
    S, D = cfg.source, cfg.destination
    E = cfg.eavesdropper if eve is None else eve
    R = cfg.relays
    K = len(R)
    g_sr = np.empty((K, n)); g_rd = np.empty((K, n)); g_re = np.empty((K, n))
    for k, r in enumerate(R):
        g_sr[k] = mean_gain(cfg, dist(S, r), True) * rician_power(rng, cfg.rician_k_db, n)
        g_rd[k] = mean_gain(cfg, dist(r, D), True) * rician_power(rng, cfg.rician_k_db, n)
        g_re[k] = mean_gain(cfg, dist(r, E), False) * nakagami_power(rng, cfg.nakagami_m, n)
    g_se = mean_gain(cfg, dist(S, E), False) * nakagami_power(rng, cfg.nakagami_m, n)
    g_de = mean_gain(cfg, dist(D, E), False) * nakagami_power(rng, cfg.nakagami_m, n)
    return dict(sr=g_sr, rd=g_rd, re=g_re, se=g_se, de=g_de)


# ----------------------------------------------------------------------------
# End-to-end SINRs (Section II, eqs. (7)-(19) of the manuscript)
# ----------------------------------------------------------------------------


def sinr_hd_af(ps, pr, ch, n0):
    """One-way HD AF, no jamming. Arrays broadcast over relays (K, N)."""
    g1 = ps * ch["sr"] / n0
    g2 = pr * ch["rd"] / n0
    g2e = pr * ch["re"] / n0
    gd = g1 * g2 / (g1 + g2 + 1)
    ge2 = g1 * g2e / (g1 + g2e + 1)
    ge1 = ps * ch["se"] / n0
    return gd, ge1 + ge2


def sinr_hd_daj(ps, pr, pj, ch, n0):
    """One-way HD AF with destination-assisted jamming in phase 1."""
    g1 = ps * ch["sr"] / n0
    gj = pj * ch["rd"] / n0          # jamming at relay (reciprocal D->R channel)
    g2 = pr * ch["rd"] / n0
    g2e = pr * ch["re"] / n0
    gd = g1 * g2 / (g1 + g2 + gj + 1)
    ge2 = g1 * g2e / (g2e * (gj + 1) + g1 + gj + 1)
    ge1 = (ps * ch["se"] / n0) / (pj * ch["de"] / n0 + 1)
    return gd, ge1 + ge2


def sinr_fd_daj(ps, pr, pj, beta, ch, n0):
    """FD AF relay with RSI; FD destination jams while receiving."""
    g1 = ps * ch["sr"] / n0
    gj = pj * ch["rd"] / n0
    g2 = pr * ch["rd"] / n0
    g2e = pr * ch["re"] / n0
    grsi = beta * pr / n0            # RSI at relay, normalised to noise
    grsi_d = beta * pj / n0          # RSI at destination (own jamming)
    gje = pj * ch["de"] / n0         # direct jamming at Eve
    den_relay = g1 + gj + grsi + 1
    gd = g1 * g2 / (g2 * (grsi + 1) + (grsi_d + 1) * den_relay)
    a = g2e / den_relay              # G^2 |h_RE|^2 normalised
    ge_rel = a * g1 / (a * (gj + grsi + 1) + gje + 1)
    ge_dir = (ps * ch["se"] / n0) / (gje + 1)
    return gd, ge_dir + ge_rel


def secrecy(gd, ge, prelog):
    ratio = (1 + gd) / (1 + ge)
    cs = np.maximum(prelog * np.log2(ratio), 0.0)
    return cs, ratio


# ----------------------------------------------------------------------------
# Accumulators
# ----------------------------------------------------------------------------


class Stat:
    def __init__(self, npts):
        self.s = np.zeros(npts); self.s2 = np.zeros(npts)
        self.out = np.zeros(npts); self.cd = np.zeros(npts); self.ce = np.zeros(npts)
        self.n = 0

    def add(self, i, cs, out_mask, cd, ce):
        self.s[i] += cs.sum(); self.s2[i] += (cs ** 2).sum()
        self.out[i] += out_mask.sum(); self.cd[i] += cd.sum(); self.ce[i] += ce.sum()

    def finalize(self, n):
        asc = self.s / n
        var = np.maximum(self.s2 / n - asc ** 2, 0)
        sop = self.out / n
        return dict(asc=asc, asc_ci=1.96 * np.sqrt(var / n), sop=sop,
                    sop_ci=1.96 * np.sqrt(np.maximum(sop * (1 - sop), 0) / n),
                    cd=self.cd / n, ce=self.ce / n, n=n)


def evaluate_point(cfg, ch, pt_w, rho_j=None, beta_db=None):
    """Compute per-realisation secrecy for every scheme at one total power."""
    n0 = cfg.noise_w
    rho = cfg.rho_j if rho_j is None else rho_j
    beta = 10 ** ((cfg.beta_db if beta_db is None else beta_db) / 10)
    beta_ideal = 10 ** (cfg.beta_ideal_db / 10)
    k0 = cfg.fixed_relay
    out = {}

    # power splits
    ps0 = pr0 = pt_w / 2
    pj = rho * pt_w
    psj = prj = (pt_w - pj) / 2
    thr_hd = 2 ** (cfg.rs / 0.5)
    thr_fd = 2 ** (cfg.rs / 1.0)

    def pack(gd, ge, pl, thr):
        cs, ratio = secrecy(gd, ge, pl)
        return cs, ratio < thr, pl * np.log2(1 + gd), pl * np.log2(1 + ge)

    # HD-AF (all relays, then pick)
    gd, ge = sinr_hd_af(ps0, pr0, ch, n0)
    out["HD-AF"] = pack(gd[k0], ge[k0], 0.5, thr_hd)
    ratio = (1 + gd) / (1 + ge)
    sel_opt = np.argmax(ratio, axis=0)
    sel_con = np.argmax(gd, axis=0)
    cols = np.arange(gd.shape[1])
    out["HD-RS"] = pack(gd[sel_opt, cols], ge[sel_opt, cols], 0.5, thr_hd)
    out["HD-RS-conv"] = pack(gd[sel_con, cols], ge[sel_con, cols], 0.5, thr_hd)

    # HD-DAJ
    gd, ge = sinr_hd_daj(psj, prj, pj, ch, n0)
    out["HD-DAJ"] = pack(gd[k0], ge[k0], 0.5, thr_hd)
    ratio = (1 + gd) / (1 + ge)
    sel_opt = np.argmax(ratio, axis=0)
    sel_con = np.argmax(gd, axis=0)
    out["HD-RS-DAJ"] = pack(gd[sel_opt, cols], ge[sel_opt, cols], 0.5, thr_hd)
    out["HD-RS-DAJ-conv"] = pack(gd[sel_con, cols], ge[sel_con, cols], 0.5, thr_hd)

    # FD-DAJ (fixed relay), practical and near-ideal RSI
    chk = {k: (v[k0] if v.ndim == 2 else v) for k, v in ch.items()}
    gd, ge = sinr_fd_daj(psj, prj, pj, beta, chk, n0)
    out["FD-DAJ"] = pack(gd, ge, 1.0, thr_fd)
    gd, ge = sinr_fd_daj(psj, prj, pj, beta_ideal, chk, n0)
    out["FD-DAJ-ideal"] = pack(gd, ge, 1.0, thr_fd)
    return out


SCHEMES = ["HD-AF", "HD-DAJ", "FD-DAJ", "FD-DAJ-ideal", "HD-RS", "HD-RS-DAJ",
           "HD-RS-conv", "HD-RS-DAJ-conv"]


def sweep(cfg: Config, grid, setter, eve_grid=None, label="sweep"):
    """Generic Monte Carlo sweep. setter(cfg, x) -> (pt_w, rho_j, beta_db, eve)."""
    rng = np.random.default_rng(cfg.seed)
    npts = len(grid)
    stats = {s: Stat(npts) for s in SCHEMES}
    done = 0
    while done < cfg.n_samples:
        n = min(cfg.chunk, cfg.n_samples - done)
        if eve_grid is None:
            ch = draw_channels(cfg, rng, n)
        state = rng.bit_generator.state
        for i, x in enumerate(grid):
            pt_w, rho, beta_db, eve = setter(cfg, x)
            if eve_grid is not None:
                # common random numbers: same fading, moved eavesdropper
                rng.bit_generator.state = state
                ch = draw_channels(cfg, rng, n, eve=eve)
            res = evaluate_point(cfg, ch, pt_w, rho, beta_db)
            for s in SCHEMES:
                stats[s].add(i, *res[s])
        done += n
    return {s: stats[s].finalize(cfg.n_samples) for s in SCHEMES}


# ----------------------------------------------------------------------------
# Validation against closed form (single-hop Rayleigh wiretap channel)
# ----------------------------------------------------------------------------


def validation(n=1_000_000, seed=7, rs=0.5, gbar_e_db=10.0):
    rng = np.random.default_rng(seed)
    gbar_d_db = np.arange(0, 41, 2)
    ge_bar = 10 ** (gbar_e_db / 10)
    sim_asc, sim_sop, th_asc, th_sop = [], [], [], []
    xe = rng.exponential(1.0, n)
    xd = rng.exponential(1.0, n)
    for gdb in gbar_d_db:
        gd_bar = 10 ** (gdb / 10)
        gd = gd_bar * xd; ge = ge_bar * xe
        cs = np.maximum(np.log2(1 + gd) - np.log2(1 + ge), 0)
        sim_asc.append(cs.mean()); sim_sop.append(np.mean(cs < rs))
        a = 1 / gd_bar; b = 1 / gd_bar + 1 / ge_bar
        th_asc.append((np.exp(a) * exp1(a) - np.exp(b) * exp1(b)) / math.log(2))
        th_sop.append(1 - gd_bar / (gd_bar + 2 ** rs * ge_bar) * math.exp(-(2 ** rs - 1) / gd_bar))
    return dict(gbar_d_db=gbar_d_db.tolist(), gbar_e_db=gbar_e_db, rs=rs,
                sim_asc=sim_asc, th_asc=th_asc, sim_sop=sim_sop, th_sop=th_sop)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def to_list(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results")))
    args = ap.parse_args()
    cfg = Config()
    if args.quick:
        cfg = replace(cfg, n_samples=50_000, chunk=50_000)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    results = {"config": {**asdict(cfg), "noise_dbm": 10 * math.log10(cfg.noise_w) + 30,
                          "pl0_db": cfg.pl0_db}}
    # geometry summary
    S, D, E = cfg.source, cfg.destination, cfg.eavesdropper
    geo = {f"R{k+1}": dict(d_SR=dist(S, r), d_RD=dist(r, D), d_RE=dist(r, E))
           for k, r in enumerate(cfg.relays)}
    geo["d_SE"] = dist(S, E); geo["d_DE"] = dist(D, E); geo["d_SD"] = dist(S, D)
    results["geometry"] = geo

    # 1) power sweep
    pts = list(cfg.pt_dbm)
    r = sweep(cfg, pts, lambda c, x: (float(dbm_to_w(x)), None, None, None))
    results["power_sweep"] = {"pt_dbm": pts, **{s: to_list(v) for s, v in r.items()}}
    print("power sweep done")

    # 2) RSI sweep at 10 and 30 dBm
    betas = list(range(-140, -69, 5))
    results["rsi_sweep"] = {"beta_db": betas}
    for p in (10, 30):
        r = sweep(cfg, betas, lambda c, x, p=p: (float(dbm_to_w(p)), None, x, None))
        results["rsi_sweep"][f"pt{p}"] = {s: to_list(v) for s, v in r.items()}
    print("rsi sweep done")

    # 3) jamming-fraction sweep at 15 and 30 dBm
    rhos = [round(x, 3) for x in np.arange(0.0, 0.601, 0.025)]
    results["rho_sweep"] = {"rho_j": rhos}
    for p in (15, 30):
        r = sweep(cfg, rhos, lambda c, x, p=p: (float(dbm_to_w(p)), x, None, None))
        results["rho_sweep"][f"pt{p}"] = {s: to_list(v) for s, v in r.items()}
    print("rho sweep done")

    # 4) eavesdropper position sweep at 30 dBm (y_E = 80 m)
    xs = list(range(60, 721, 30))
    cfg_e = replace(cfg, n_samples=min(cfg.n_samples, 400_000))
    r = sweep(cfg_e, xs, lambda c, x: (float(dbm_to_w(30)), None, None, (float(x), 80.0, 1.5)),
              eve_grid=xs)
    results["eve_sweep"] = {"x_e": xs, "pt_dbm": 30, **{s: to_list(v) for s, v in r.items()}}
    print("eve sweep done")

    # 5) validation
    results["validation"] = validation(n=cfg.n_samples)
    print("validation done")

    with open(out / "results.json", "w") as f:
        json.dump(results, f)
    # flat CSV of the power sweep
    ps = results["power_sweep"]
    with open(out / "power_sweep.csv", "w") as f:
        f.write("pt_dbm," + ",".join(f"{s}_asc,{s}_sop" for s in SCHEMES) + "\n")
        for i, p in enumerate(pts):
            f.write(f"{p}," + ",".join(f"{ps[s]['asc'][i]:.6g},{ps[s]['sop'][i]:.6g}"
                                       for s in SCHEMES) + "\n")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
