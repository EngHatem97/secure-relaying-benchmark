#!/usr/bin/env python3
"""
Extensions of the secrecy benchmark (revision for Computer Networks).

1. Optimised jamming fraction rho_J at every power level (pilot selection on an
   independent sample, evaluation on the main sample); fixed rho_J = 0.15 kept as
   a secondary case.
2. Per-frame energy normalisation: HD nodes are active for half of the frame, so
   with the same energy per frame they may transmit twice the power while active
   (P_S + P_R + P_J = 2 P_T); FD nodes are unchanged.
3. Exact semi-analytical validation of HD-AF secrecy under Rayleigh fading
   (conditional closed form + Gauss quadrature), including the closed-form CDF of
   the end-to-end AF SNR.
4. Outdated CSI at the relays and at the selection controller (first-order
   correlation model with coefficient rho_c).

Run: python3 extensions.py [--quick] [--out DIR]   -> DIR/results_ext.json (default: results/)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.special import k1

from secrecy_benchmark import (Config, dbm_to_w, dist, draw_channels, evaluate_point, mean_gain,
                               secrecy, sinr_fd_daj, sinr_hd_daj, Stat, SCHEMES, to_list)

JAM = ["HD-DAJ", "HD-RS-DAJ", "HD-RS-DAJ-conv", "FD-DAJ", "FD-DAJ-ideal"]
NOJAM = ["HD-AF", "HD-RS", "HD-RS-conv"]
HD = ["HD-AF", "HD-DAJ", "HD-RS", "HD-RS-DAJ", "HD-RS-conv", "HD-RS-DAJ-conv"]
RHO_GRID = [round(x, 3) for x in np.arange(0.0, 0.601, 0.025)]


# ----------------------------------------------------------------------------
# Jamming schemes only (faster than evaluate_point)
# ----------------------------------------------------------------------------
def eval_jam(cfg, ch, pt_w, rho, beta_db=None, which=JAM):
    n0 = cfg.noise_w
    beta = 10 ** ((cfg.beta_db if beta_db is None else beta_db) / 10)
    beta_ideal = 10 ** (cfg.beta_ideal_db / 10)
    k0 = cfg.fixed_relay
    pj = rho * pt_w
    ps = pr = (pt_w - pj) / 2
    thr_hd, thr_fd = 2 ** (cfg.rs / 0.5), 2 ** (cfg.rs / 1.0)
    out = {}

    def pack(gd, ge, pl, thr):
        cs, ratio = secrecy(gd, ge, pl)
        return cs, ratio < thr, pl * np.log2(1 + gd), pl * np.log2(1 + ge)

    if any(s in which for s in ("HD-DAJ", "HD-RS-DAJ", "HD-RS-DAJ-conv")):
        gd, ge = sinr_hd_daj(ps, pr, pj, ch, n0)
        cols = np.arange(gd.shape[1])
        if "HD-DAJ" in which:
            out["HD-DAJ"] = pack(gd[k0], ge[k0], 0.5, thr_hd)
        if "HD-RS-DAJ" in which:
            sel = np.argmax((1 + gd) / (1 + ge), axis=0)
            out["HD-RS-DAJ"] = pack(gd[sel, cols], ge[sel, cols], 0.5, thr_hd)
        if "HD-RS-DAJ-conv" in which:
            sel = np.argmax(gd, axis=0)
            out["HD-RS-DAJ-conv"] = pack(gd[sel, cols], ge[sel, cols], 0.5, thr_hd)
    if "FD-DAJ" in which or "FD-DAJ-ideal" in which:
        chk = {k: (v[k0] if v.ndim == 2 else v) for k, v in ch.items()}
        if "FD-DAJ" in which:
            gd, ge = sinr_fd_daj(ps, pr, pj, beta, chk, n0)
            out["FD-DAJ"] = pack(gd, ge, 1.0, thr_fd)
        if "FD-DAJ-ideal" in which:
            gd, ge = sinr_fd_daj(ps, pr, pj, beta_ideal, chk, n0)
            out["FD-DAJ-ideal"] = pack(gd, ge, 1.0, thr_fd)
    return out


def mc_grid(cfg, points, func, schemes, n, seed, chunk=200_000):
    """points: list of hashable keys; func(ch, key) -> dict scheme -> pack tuple."""
    rng = np.random.default_rng(seed)
    stats = {s: Stat(len(points)) for s in schemes}
    done = 0
    while done < n:
        m = min(chunk, n - done)
        ch = draw_channels(cfg, rng, m)
        for i, key in enumerate(points):
            res = func(ch, key)
            for s in schemes:
                if s in res:
                    stats[s].add(i, *res[s])
        done += m
    return {s: stats[s].finalize(n) for s in schemes}


# ----------------------------------------------------------------------------
# 1 + 2. Optimised rho_J (pilot) and per-frame energy normalisation
# ----------------------------------------------------------------------------
def pilot_rho(cfg, powers_w, n_pilot, seed, beta_db=None, which=JAM):
    """Return dict scheme -> (rho_asc[], rho_sop[]) chosen on an independent sample."""
    keys = [(i, j) for i in range(len(powers_w)) for j in range(len(RHO_GRID))]
    res = mc_grid(cfg, keys, lambda ch, k: eval_jam(cfg, ch, powers_w[k[0]], RHO_GRID[k[1]], beta_db, which),
                  which, n_pilot, seed)
    out = {}
    for s in which:
        asc = res[s]["asc"].reshape(len(powers_w), len(RHO_GRID))
        sop = res[s]["sop"].reshape(len(powers_w), len(RHO_GRID))
        r_asc = [RHO_GRID[int(np.argmax(a))] for a in asc]
        r_sop = []
        for a, p in zip(asc, sop):
            cand = np.flatnonzero(p <= p.min() + 1e-12)
            r_sop.append(RHO_GRID[int(cand[np.argmax(a[cand])])])
        out[s] = (r_asc, r_sop)
    return out


def eval_at_rho(cfg, powers_w, rho_tab, n, seed, beta_db=None, which=JAM, metric="both"):
    """Evaluate each scheme at its own rho per power: ASC from rho_asc, SOP from rho_sop."""
    keys = [(i, m) for i in range(len(powers_w)) for m in ("asc", "sop")]

    def f(ch, key):
        i, m = key
        res = {}
        for s in which:
            rho = rho_tab[s][0][i] if m == "asc" else rho_tab[s][1][i]
            res.update({s: eval_jam(cfg, ch, powers_w[i], rho, beta_db, [s])[s]})
        return res
    r = mc_grid(cfg, keys, f, which, n, seed)
    out = {}
    for s in which:
        a = {k: v.reshape(len(powers_w), 2) if isinstance(v, np.ndarray) else v for k, v in r[s].items()}
        out[s] = dict(asc=a["asc"][:, 0], asc_ci=a["asc_ci"][:, 0], cd=a["cd"][:, 0], ce=a["ce"][:, 0],
                      sop=a["sop"][:, 1], sop_ci=a["sop_ci"][:, 1], n=n,
                      rho_asc=np.array(rho_tab[s][0]), rho_sop=np.array(rho_tab[s][1]))
    return out


def eval_nojam(cfg, powers_w, n, seed):
    def f(ch, i):
        r = evaluate_point(cfg, ch, powers_w[i])
        return {s: r[s] for s in NOJAM}
    return mc_grid(cfg, list(range(len(powers_w))), f, NOJAM, n, seed)


# ----------------------------------------------------------------------------
# 3. HD-AF under Rayleigh fading: Monte Carlo vs exact semi-analytical result
# ----------------------------------------------------------------------------
def af_cdf_closed(x, g1, g2):
    """Closed-form CDF of g1*g2/(g1+g2+1) for independent exponential SNRs (means g1, g2)."""
    x = np.asarray(x, float)
    z = 2 * np.sqrt(x * (x + 1) / (g1 * g2))
    with np.errstate(over="ignore", invalid="ignore"):
        surv = z * np.exp(-x * (1 / g1 + 1 / g2)) * k1(np.maximum(z, 1e-300))
    surv = np.where(x <= 0, 1.0, surv)
    return 1 - surv


def af_cond_surv(t, g1, g2bar):
    """P(gamma_D > t | gamma_1 = g1) for gamma_D = g1*g2/(g1+g2+1), g2 ~ Exp(g2bar)."""
    t = np.asarray(t, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        val = np.exp(-t * (g1 + 1) / ((g1 - t) * g2bar))
    return np.where(t < g1, val, 0.0)


def hd_af_rayleigh_semianalytic(g1bar, g2bar, g2ebar, gsebar, rs, kappa=0.5, n_lag=64, n_leg=40):
    """Exact SOP and ASC of HD-AF with MRC eavesdropper (direct + relayed copy), Rayleigh fading.

    Conditioned on gamma_1, gamma_D and gamma_E are independent and the conditional survival
    function of gamma_D is in closed form (af_cond_surv, eq. (A.5)). The expectation over
    (gamma_2E, gamma_SE) uses an n_lag-point Gauss-Laguerre product rule, the integral over
    gamma_1 adaptive quadrature from the point where the integrand becomes nonzero, and the
    ASC integral over t an n_leg-point Gauss-Legendre rule.
    """
    thr = 2 ** (rs / kappa)
    # SOP: the conditional survival is zero for gamma_1 below the root gamma_1* of
    # gamma_1 = thr*(1 + gamma_SE + Z(gamma_1)) - 1, so the inner gamma_1 integral is taken on
    # [gamma_1*, inf) with adaptive quadrature; the outer expectation over (gamma_2E, gamma_SE)
    # uses an n_lag-point Gauss-Laguerre product rule.
    uo, wo = np.polynomial.laguerre.laggauss(n_lag)
    p_sec = 0.0
    for a, wa in zip(uo, wo):
        b2e = g2ebar * a
        for b, wb in zip(uo, wo):
            bse = gsebar * b
            c = thr * (1 + bse) - 1
            bq = b2e + 1 - c - thr * b2e
            g1s = (-bq + math.sqrt(bq * bq + 4 * c * (b2e + 1))) / 2

            def f(g1, b2e=b2e, bse=bse):
                xk = thr * (1 + bse + g1 * b2e / (g1 + b2e + 1)) - 1
                return math.exp(-g1 / g1bar) / g1bar * float(af_cond_surv(xk, g1, g2bar))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", integrate.IntegrationWarning)
                val, _ = integrate.quad(f, g1s, np.inf, limit=200, epsabs=1e-12, epsrel=1e-10)
            p_sec += wa * wb * val
    sop = float(1 - p_sec)
    # ASC = kappa/ln2 * E[ int_{gE}^{g1} surv_D(t|g1)/(1+t) dt ]; the inner integral is zero unless
    # gamma_1 exceeds the root of gamma_1 = gamma_SE + Z(gamma_1), so the gamma_1 integral is again
    # taken from that root with adaptive quadrature and the t-integral with Gauss-Legendre.
    v, wv = np.polynomial.legendre.leggauss(n_leg)
    acc = 0.0
    for a_, wa in zip(uo, wo):
        b2e = g2ebar * a_
        for b_, wb in zip(uo, wo):
            bse = gsebar * b_
            bq = 1 - bse
            g1r = (-bq + math.sqrt(bq * bq + 4 * bse * (b2e + 1))) / 2

            def h(g1, b2e=b2e, bse=bse):
                ge = bse + g1 * b2e / (g1 + b2e + 1)
                if ge >= g1:
                    return 0.0
                # logarithmic substitution 1 + t = (1 + ge) * r**s, r = (1 + g1)/(1 + ge), absorbs 1/(1 + t)
                lr = math.log((1 + g1) / (1 + ge))
                tk = (1 + ge) * np.exp(lr * (v + 1) / 2) - 1
                inner = np.sum(wv * af_cond_surv(tk, g1, g2bar)) * lr / 2
                return math.exp(-g1 / g1bar) / g1bar * float(inner)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", integrate.IntegrationWarning)
                val, _ = integrate.quad(h, g1r, np.inf, limit=200, epsabs=1e-12, epsrel=1e-10)
            acc += wa * wb * val
    asc = kappa / math.log(2) * acc
    return sop, asc


def hd_af_rayleigh_validation(n=1_000_000, seed=11, rs=0.5, offset_db=-20.0, n_lag=64):
    rng = np.random.default_rng(seed)
    gbar_db = np.arange(0, 41, 2.5)
    e = rng.exponential(1.0, (4, n))
    out = dict(gbar_db=gbar_db.tolist(), eve_offset_db=offset_db, rs=rs,
               sim_sop=[], sim_sop_ci=[], sim_asc=[], sim_asc_ci=[], th_sop=[], th_asc=[],
               sim_main_out=[], th_main_out=[])
    thr = 2 ** (rs / 0.5)
    for gdb in gbar_db:
        g = 10 ** (gdb / 10); ge = 10 ** ((gdb + offset_db) / 10)
        g1, g2, g2e, gse = g * e[0], g * e[1], ge * e[2], ge * e[3]
        gd = g1 * g2 / (g1 + g2 + 1)
        gE = gse + g1 * g2e / (g1 + g2e + 1)
        cs = np.maximum(0.5 * np.log2((1 + gd) / (1 + gE)), 0)
        sop = np.mean(cs < rs)
        out["sim_sop"].append(float(sop))
        out["sim_sop_ci"].append(float(1.96 * math.sqrt(max(sop * (1 - sop), 0) / n)))
        out["sim_asc"].append(float(cs.mean()))
        out["sim_asc_ci"].append(float(1.96 * cs.std() / math.sqrt(n)))
        s_th, a_th = hd_af_rayleigh_semianalytic(g, g, ge, ge, rs, n_lag=n_lag)
        out["th_sop"].append(s_th); out["th_asc"].append(a_th)
        out["sim_main_out"].append(float(np.mean(gd < thr - 1)))
        out["th_main_out"].append(float(af_cdf_closed(thr - 1, g, g)))
    return out


# ----------------------------------------------------------------------------
# 4. Outdated CSI at the relays and at the selection controller
# ----------------------------------------------------------------------------
def draw_channels_outdated(cfg, rng, n, rho_c):
    """True and outdated (estimated) power gains; estimate = rho_c*h + sqrt(1-rho_c^2)*w on the
    scattered (Rician) or Gaussian (Nakagami-2) components; LoS components are constant."""
    S, D, E, R = cfg.source, cfg.destination, cfg.eavesdropper, cfg.relays
    K = len(R)
    k = 10 ** (cfg.rician_k_db / 10); los = math.sqrt(k / (k + 1)); sc = math.sqrt(1 / (2 * (k + 1)))
    a = math.sqrt(max(1 - rho_c ** 2, 0.0))

    def cg(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def rician(shape):
        s = cg(shape); w = cg(shape)
        h = los + sc * s; hh = los + sc * (rho_c * s + a * w)
        return np.abs(h) ** 2, np.abs(hh) ** 2

    def nak2(shape):  # Nakagami-m (m = 2): mean of two unit-power complex Gaussians
        s = cg((2,) + shape) / math.sqrt(2); w = cg((2,) + shape) / math.sqrt(2)
        hh = rho_c * s + a * w
        return (np.abs(s) ** 2).sum(0) / 2, (np.abs(hh) ** 2).sum(0) / 2

    true, est = {}, {}
    sr = np.empty((2, K, n)); rd = np.empty((2, K, n)); re = np.empty((2, K, n))
    for i, r in enumerate(R):
        g = rician(n); sr[:, i] = [mean_gain(cfg, dist(S, r), True) * g[0], mean_gain(cfg, dist(S, r), True) * g[1]]
        g = rician(n); rd[:, i] = [mean_gain(cfg, dist(r, D), True) * g[0], mean_gain(cfg, dist(r, D), True) * g[1]]
        g = nak2((n,)); re[:, i] = [mean_gain(cfg, dist(r, E), False) * g[0], mean_gain(cfg, dist(r, E), False) * g[1]]
    gse = nak2((n,)); gde = nak2((n,))
    mse, mde = mean_gain(cfg, dist(S, E), False), mean_gain(cfg, dist(D, E), False)
    for j, d in enumerate((true, est)):
        d.update(sr=sr[j], rd=rd[j], re=re[j], se=mse * gse[j], de=mde * gde[j])
    return true, est


def sinr_given_gain(ps, pr, pj, ch, est, n0):
    """HD AF (pj = 0) or HD-DAJ SINRs when the relay gain is computed from outdated CSI.
    The destination removes its own forwarded jamming (it knows the effective cascaded channel)."""
    G2 = pr / (ps * est["sr"] + pj * est["rd"] + n0)
    gd = G2 * ps * ch["sr"] * ch["rd"] / (n0 * (G2 * ch["rd"] + 1))
    ge2 = G2 * ps * ch["sr"] * ch["re"] / (G2 * ch["re"] * (pj * ch["rd"] + n0) + n0)
    ge1 = ps * ch["se"] / (pj * ch["de"] + n0)
    return gd, ge1 + ge2


def eval_outdated(cfg, ch, est, pt_w, rho):
    """rho: dict scheme -> jamming fraction (0 for HD-AF/HD-RS)."""
    n0 = cfg.noise_w; k0 = cfg.fixed_relay
    thr = 2 ** (cfg.rs / 0.5)
    out = {}

    def pack(gd, ge):
        cs, ratio = secrecy(gd, ge, 0.5)
        return cs, ratio < thr, 0.5 * np.log2(1 + gd), 0.5 * np.log2(1 + ge)

    for s in HD:
        r = rho.get(s, 0.0)
        pj = r * pt_w; ps = pr = (pt_w - pj) / 2
        gd, ge = sinr_given_gain(ps, pr, pj, ch, est, n0)              # actual SINRs
        cols = np.arange(gd.shape[1])
        if s in ("HD-AF", "HD-DAJ"):
            out[s] = pack(gd[k0], ge[k0])
            continue
        gdh, geh = sinr_given_gain(ps, pr, pj, est, est, n0)           # controller's (outdated) view
        sel = np.argmax(gdh, axis=0) if s.endswith("conv") else np.argmax((1 + gdh) / (1 + geh), axis=0)
        out[s] = pack(gd[sel, cols], ge[sel, cols])
    return out


def outdated_sweep(cfg, pt_dbm, rho, rho_cs, n, seed):
    pt_w = float(dbm_to_w(pt_dbm))
    stats = {s: Stat(len(rho_cs)) for s in HD}
    for i, rc in enumerate(rho_cs):
        rng = np.random.default_rng(seed)          # common random numbers across rho_c
        done = 0
        while done < n:
            m = min(200_000, n - done)
            ch, est = draw_channels_outdated(cfg, rng, m, rc)
            res = eval_outdated(cfg, ch, est, pt_w, rho)
            for s in HD:
                stats[s].add(i, *res[s])
            done += m
    return {s: to_list(stats[s].finalize(n)) for s in HD}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results")))
    args = ap.parse_args()
    cfg = Config()
    n, n_pilot = (cfg.n_samples, 200_000) if not args.quick else (50_000, 20_000)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    R = {"n_main": n, "n_pilot": n_pilot, "pilot_seed": 7777, "main_seed": cfg.seed, "rho_grid": RHO_GRID}
    t0 = time.time()

    # --- optimised rho_J, instantaneous power budget -------------------------------
    pts = list(cfg.pt_dbm)
    pw = [float(dbm_to_w(p)) for p in pts]
    tab = pilot_rho(cfg, pw, n_pilot, 7777)
    opt = eval_at_rho(cfg, pw, tab, n, cfg.seed)
    R["power_opt"] = {"pt_dbm": pts, **{s: to_list(v) for s, v in opt.items()}}
    print("opt rho power sweep", round(time.time() - t0)); t0 = time.time()

    # --- per-frame energy normalisation: HD nodes transmit 2 P_T while active ---------
    pw2 = [2 * p for p in pw]
    hdjam = ["HD-DAJ", "HD-RS-DAJ", "HD-RS-DAJ-conv"]
    tab2 = pilot_rho(cfg, pw2, n_pilot, 7777, which=hdjam)
    opt2 = eval_at_rho(cfg, pw2, tab2, n, cfg.seed, which=hdjam)
    nj2 = eval_nojam(cfg, pw2, n, cfg.seed)
    fixed2 = mc_grid(cfg, list(range(len(pw2))),
                     lambda ch, i: {s: v for s, v in evaluate_point(cfg, ch, pw2[i]).items() if s in HD}, HD, n, cfg.seed)
    R["power_energy"] = {"pt_dbm": pts, "opt": {**{s: to_list(v) for s, v in opt2.items()},
                                                 **{s: to_list(v) for s, v in nj2.items()}},
                         "fixed": {s: to_list(v) for s, v in fixed2.items()}}
    print("energy-normalised sweep", round(time.time() - t0)); t0 = time.time()

    # --- RSI sweep with optimised rho_J for FD-DAJ --------------------------------------
    betas = list(range(-140, -69, 5))
    R["rsi_opt"] = {"beta_db": betas}
    for p in (10, 30):
        p_w = float(dbm_to_w(p))
        rows = {"rho": [], "asc": [], "asc_ci": [], "sop": []}
        for b in betas:
            t = pilot_rho(cfg, [p_w], n_pilot, 7777, beta_db=b, which=["FD-DAJ"])
            e = eval_at_rho(cfg, [p_w], t, n, cfg.seed, beta_db=b, which=["FD-DAJ"])["FD-DAJ"]
            rows["rho"].append(float(e["rho_asc"][0])); rows["asc"].append(float(e["asc"][0]))
            rows["asc_ci"].append(float(e["asc_ci"][0])); rows["sop"].append(float(e["sop"][0]))
        R["rsi_opt"][f"pt{p}"] = rows
    print("rsi opt sweep", round(time.time() - t0)); t0 = time.time()

    # --- eavesdropper position at 30 dBm, rho_J fixed at the value optimised for the nominal geometry
    i30 = pts.index(30)
    xs = list(range(60, 721, 30))
    rng0 = np.random.default_rng(cfg.seed)
    stats = {s: Stat(len(xs)) for s in SCHEMES}
    done = 0
    while done < n:
        m = min(cfg.chunk, n - done)
        state = rng0.bit_generator.state
        for i, x in enumerate(xs):
            rng0.bit_generator.state = state
            ch = draw_channels(cfg, rng0, m, eve=(float(x), 80.0, 1.5))
            res = evaluate_point(cfg, ch, pw[i30])
            for s in NOJAM:
                stats[s].add(i, *res[s])
            for s in JAM:
                r = eval_jam(cfg, ch, pw[i30], tab[s][0][i30], None, [s])
                stats[s].add(i, *r[s])
        done += m
    R["eve_opt"] = {"x_e": xs, "pt_dbm": 30, "rho": {s: tab[s][0][i30] for s in JAM},
                    **{s: to_list(stats[s].finalize(n)) for s in SCHEMES}}
    print("eve position sweep", round(time.time() - t0)); t0 = time.time()

    # --- outdated CSI ---------------------------------------------------------------------
    rho_cs = [1.0, 0.99, 0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]
    i15 = pts.index(15)
    jam_hd = ["HD-DAJ", "HD-RS-DAJ", "HD-RS-DAJ-conv"]
    r30 = {s: tab[s][0][i30] for s in jam_hd}; r15 = {s: tab[s][1][i15] for s in jam_hd}
    R["outdated"] = {"rho_c": rho_cs,
                     "pt30": outdated_sweep(cfg, 30, r30, rho_cs, n, cfg.seed),
                     "pt15": outdated_sweep(cfg, 15, r15, rho_cs, n, cfg.seed),
                     "rho": {"pt30": r30, "pt15": r15}}
    print("outdated CSI sweep", round(time.time() - t0)); t0 = time.time()

    # --- HD-AF Rayleigh validation ----------------------------------------------------------
    R["validation_af"] = hd_af_rayleigh_validation(n=n, n_lag=64 if not args.quick else 16)
    print("validation", round(time.time() - t0))

    with open(out / "results_ext.json", "w") as f:
        json.dump(R, f)
    print("saved", out / "results_ext.json")


if __name__ == "__main__":
    main()
