#!/usr/bin/env python3
"""Figures for the revised manuscript (results + schematics). Vector PDF and 600-dpi PNG."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

HERE = Path(__file__).parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
R = json.load(open(HERE / "results" / "results.json"))

for f in font_manager.findSystemFonts():
    if "LiberationSerif" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "axes.titlesize": 8.5, "legend.fontsize": 7.2, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
    "grid.color": "#d9d9d6", "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b", "lines.linewidth": 1.4,
    "lines.markersize": 4.2, "legend.frameon": True, "legend.framealpha": 0.95,
    "legend.edgecolor": "#c9c8c3", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})

# fixed categorical order (validated palette): entity -> colour
STYLE = {
    "HD-AF":        dict(c="#2a78d6", m="o", ls="-",  label="HD-AF (fixed relay)"),
    "HD-DAJ":       dict(c="#eb6834", m="s", ls="-",  label="HD-DAJ (fixed relay)"),
    "FD-DAJ":       dict(c="#1baf7a", m="^", ls="-",  label=r"FD-DAJ, $\beta=-110$ dB"),
    "FD-DAJ-ideal": dict(c="#1baf7a", m="^", ls="--", label=r"FD-DAJ, $\beta=-130$ dB", hollow=True),
    "HD-RS":        dict(c="#eda100", m="D", ls="-",  label="HD-RS (K = 5)"),
    "HD-RS-DAJ":    dict(c="#e87ba4", m="v", ls="-",  label="HD-RS-DAJ (K = 5)"),
    "HD-RS-conv":   dict(c="#eda100", m="D", ls="--", label="HD-RS, conventional", hollow=True),
    "HD-RS-DAJ-conv": dict(c="#e87ba4", m="v", ls="--", label="HD-RS-DAJ, conventional", hollow=True),
}
INK2 = "#52514e"


def line(ax, x, y, key, every=5, **kw):
    s = STYLE[key]
    ax.plot(x, y, color=s["c"], ls=s["ls"], marker=s["m"], markevery=every,
            mfc="white" if s.get("hollow") else s["c"], mec=s["c"], mew=1.0,
            label=s["label"], **kw)


def style_ax(ax):
    ax.grid(True, which="major")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------- results
ps = R["power_sweep"]; pt = np.array(ps["pt_dbm"])
EXT = HERE / "results" / "results_ext.json"
E = json.load(open(EXT)) if EXT.exists() else None
MAIN = ["HD-AF", "HD-DAJ", "FD-DAJ", "FD-DAJ-ideal", "HD-RS", "HD-RS-DAJ"]
JAMMING = ("HD-DAJ", "FD-DAJ", "FD-DAJ-ideal", "HD-RS-DAJ", "HD-RS-DAJ-conv")
HD4 = ("HD-AF", "HD-DAJ", "HD-RS", "HD-RS-DAJ")


def opt(key, metric="asc"):
    """Adaptive-rho curve for jamming schemes; the rho-independent curve otherwise."""
    if key in JAMMING:
        return np.array(E["power_opt"][key][metric], float)
    return np.array(ps[key][metric], float)


def energy(key, metric="asc"):
    return np.array(E["power_energy"]["opt"][key][metric], float)


def fixed_overlay(ax, key, y):
    s = STYLE[key]
    ax.plot(pt, y, color=s["c"], ls=(0, (2.2, 1.6)), lw=0.9, alpha=0.85)


def fixed_handle():
    from matplotlib.lines import Line2D
    return Line2D([], [], color=INK2, ls=(0, (2.2, 1.6)), lw=0.9)


def fig_asc():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75), sharey=True)
    ax = axes[0]
    for k in MAIN:
        line(ax, pt, opt(k), k)
    for k in ("HD-DAJ", "HD-RS-DAJ", "FD-DAJ"):
        fixed_overlay(ax, k, ps[k]["asc"])
    ax.set_title("(a) Equal instantaneous power", loc="left")
    h, l = ax.get_legend_handles_labels()
    h.append(fixed_handle()); l.append(r"fixed $\rho_J=0.15$")
    ax = axes[1]
    for k in ("HD-AF", "HD-DAJ", "HD-RS", "HD-RS-DAJ"):
        line(ax, pt, energy(k), k)
    for k in ("FD-DAJ", "FD-DAJ-ideal"):
        line(ax, pt, opt(k), k)
    ax.set_title("(b) Equal energy per frame", loc="left")
    for ax in axes:
        ax.set_xlabel(r"Total transmit power, $P_T$ (dBm)")
        ax.set_xlim(-10, 40); ax.set_ylim(0, 7.2); style_ax(ax)
    axes[0].set_ylabel("Average secrecy capacity (bit/s/Hz)")
    axes[0].legend(h, l, loc="upper left", fontsize=6.6)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_asc_vs_power")


def fig_sop():
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for k in MAIN:
        y = opt(k, "sop"); y[y <= 0] = np.nan
        line(ax, pt, y, k)
    for k in ("HD-DAJ", "HD-RS-DAJ", "FD-DAJ"):
        y = np.array(ps[k]["sop"], float); y[y <= 0] = np.nan
        fixed_overlay(ax, k, y)
    ax.axhline(0.1, color=INK2, lw=0.7, ls=":")
    ax.text(39.5, 0.125, r"$P_{\rm out}=0.1$", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(1e-7, 1.3); ax.set_xlim(-10, 40)
    ax.set_xlabel(r"Total transmit power, $P_T$ (dBm)")
    ax.set_ylabel("Secrecy outage probability")
    style_ax(ax)
    h, l = ax.get_legend_handles_labels(); h.append(fixed_handle()); l.append(r"fixed $\rho_J=0.15$")
    ax.legend(h, l, loc="lower left", ncol=1, fontsize=6.1, handlelength=1.8, borderaxespad=0.3)
    save(fig, "fig_sop_vs_power")


def crossing(x, y, level):
    x = np.asarray(x, float); y = np.asarray(y, float)
    for i in range(1, len(x)):
        if (y[i - 1] - level) * (y[i] - level) <= 0 and y[i - 1] != y[i]:
            return x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    return None


def fig_rsi():
    ro = E["rsi_opt"]; b = np.array(ro["beta_db"]); rs = R["rsi_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.85))
    out = {}
    for ax, p, tag, ptv in zip(axes, ("pt10", "pt30"), ("(a)", "(b)"), (10, 30)):
        i = list(pt).index(ptv)
        inst = {k: opt(k)[i] for k in HD4}
        en = {k: energy(k)[i] for k in HD4}
        for k in HD4:
            s = STYLE[k]
            ax.axhline(inst[k], color=s["c"], ls="--", lw=1.0, label=s["label"])
        best_en = max(en.values())
        ax.axhline(best_en, color="#0b0b0b", ls=":", lw=1.2, label="best HD, equal energy per frame")
        ax.plot(b, rs[p]["FD-DAJ"]["asc"], color=STYLE["FD-DAJ"]["c"], ls=(0, (2.2, 1.6)), lw=0.9,
                label=r"FD-DAJ, fixed $\rho_J=0.15$")
        line(ax, b, ro[p]["asc"], "FD-DAJ", every=1)
        ax.lines[-1].set_label(r"FD-DAJ, adaptive $\rho_J$")
        x1 = crossing(b, ro[p]["asc"], max(inst.values()))
        x2 = crossing(b, ro[p]["asc"], best_en)
        out[p] = dict(instantaneous=x1, per_frame=x2,
                      fixed_rho=crossing(b, rs[p]["FD-DAJ"]["asc"], max(rs[p][k]["asc"][0] for k in HD4)))
        ytop = 0.95 if ptv == 10 else 5.4
        for xc, lab in ((x1, "inst."), (x2, "frame")):
            if xc is not None:
                ax.axvline(xc, color=INK2, lw=0.6, ls=":")
                ax.text(xc + 0.8, ytop * (0.93 if lab == "inst." else 0.80), f"{lab}\n{xc:.0f} dB",
                        fontsize=6.4, color=INK2, va="top")
        ax.set_xlabel(r"Residual self-interference level, $\beta$ (dB)")
        ax.set_title(f"{tag} $P_T = {ptv}$ dBm", loc="left")
        ax.set_xlim(-140, -70); ax.set_ylim(0, ytop)
        style_ax(ax)
    axes[0].set_ylabel("Average secrecy capacity (bit/s/Hz)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.subplots_adjust(wspace=0.22)
    save(fig, "fig_rsi_sensitivity")
    return out


def fig_rho():
    rh = R["rho_sweep"]; rho = np.array(rh["rho_j"])
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45))
    fig.subplots_adjust(wspace=0.38)
    for k in ("HD-DAJ", "FD-DAJ", "HD-RS-DAJ"):
        line(axes[0], rho, rh["pt30"][k]["asc"], k, every=2)
        y = np.array(rh["pt15"][k]["sop"], float); y[y <= 0] = np.nan
        line(axes[1], rho, y, k, every=2)
    for ax in axes[:2]:
        ax.axvline(0.15, color=INK2, lw=0.7, ls=":")
        ax.set_xlabel(r"Jamming power fraction, $\rho_J$")
        ax.set_xlim(0, 0.6)
        style_ax(ax)
    axes[0].text(0.16, 0.35, r"$\rho_J=0.15$", fontsize=6.6, color=INK2)
    axes[0].set_ylabel("Average secrecy capacity (bit/s/Hz)")
    axes[0].set_title(r"(a) ASC, $P_T = 30$ dBm", loc="left")
    axes[0].set_ylim(0, 3.3)
    axes[1].set_yscale("log"); axes[1].set_ylabel("Secrecy outage probability")
    axes[1].set_title(r"(b) SOP, $P_T = 15$ dBm", loc="left")
    ax = axes[2]; po = E["power_opt"]
    for k in ("HD-DAJ", "FD-DAJ", "FD-DAJ-ideal", "HD-RS-DAJ"):
        s = STYLE[k]
        ax.step(pt, po[k]["rho_asc"], where="mid", color=s["c"], ls=s["ls"], lw=1.2, label=s["label"])
    ax.axhline(0.15, color=INK2, lw=0.7, ls=":")
    ax.set_xlabel(r"Total transmit power, $P_T$ (dBm)"); ax.set_ylabel(r"ASC-optimal $\rho_J^\star$")
    ax.set_title(r"(c) Adaptive $\rho_J^\star(P_T)$", loc="left")
    ax.set_xlim(10, 40); ax.set_ylim(-0.01, 0.36); style_ax(ax)
    ax.legend(loc="upper left", fontsize=5.9, handlelength=1.6)
    axes[0].legend(loc="lower left", fontsize=6.2)
    save(fig, "fig_jamming_fraction")


def fig_csi():
    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    ax.plot(pt, ps["HD-AF"]["asc"], color="#9a9893", lw=1.0, ls="-", label="HD-AF (reference)")
    for k in ("HD-RS", "HD-RS-conv", "HD-RS-DAJ", "HD-RS-DAJ-conv"):
        line(ax, pt, opt(k), k)
    ax.set_xlabel(r"Total transmit power, $P_T$ (dBm)")
    ax.set_ylabel("Average secrecy capacity (bit/s/Hz)")
    ax.set_xlim(-10, 40); ax.set_ylim(0, 4.6)
    style_ax(ax); ax.legend(loc="upper left")
    save(fig, "fig_eve_csi")


def fig_eve_pos():
    ev = E["eve_opt"]; x = np.array(ev["x_e"])
    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    ax.axvspan(240, 360, color="#efeeea", lw=0)
    ax.text(300, 0.12, "relay\ncluster", ha="center", fontsize=6.8, color=INK2)
    ax.axvline(600, color=INK2, lw=0.6, ls=":"); ax.text(606, 0.12, "D", fontsize=7, color=INK2)
    ax.axvline(420, color=INK2, lw=0.6, ls=":"); ax.text(426, 0.12, "Table 3\nposition", fontsize=6.5, color=INK2)
    for k in ("HD-AF", "HD-DAJ", "FD-DAJ", "HD-RS", "HD-RS-DAJ"):
        line(ax, x, ev[k]["asc"], k, every=2)
    ax.set_xlabel(r"Eavesdropper position, $x_E$ (m)  ($y_E$ = 80 m)")
    ax.set_ylabel("Average secrecy capacity (bit/s/Hz)")
    ax.set_xlim(60, 720); ax.set_ylim(0, 4.9)
    style_ax(ax); ax.legend(loc="upper left", ncol=2, fontsize=6.4)
    save(fig, "fig_eve_position")


def fig_outdated():
    od = E["outdated"]; rc = np.array(od["rho_c"])
    keys = ("HD-AF", "HD-DAJ", "HD-RS", "HD-RS-conv", "HD-RS-DAJ", "HD-RS-DAJ-conv")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
    fig.subplots_adjust(wspace=0.28)
    for k in keys:
        line(axes[0], rc, od["pt30"][k]["asc"], k, every=1)
        if k in ("HD-DAJ", "HD-RS-DAJ", "HD-RS-DAJ-conv"):
            continue  # at 15 dBm the adaptive jamming fraction is zero: identical to the non-jamming curves
        y = np.array(od["pt15"][k]["sop"], float); y[y <= 0] = np.nan
        line(axes[1], rc, y, k, every=1)
    axes[0].set_ylabel("Average secrecy capacity (bit/s/Hz)")
    axes[0].set_title(r"(a) ASC, $P_T = 30$ dBm", loc="left"); axes[0].set_ylim(2.0, 3.25)
    axes[1].set_yscale("log"); axes[1].set_ylabel("Secrecy outage probability")
    axes[1].set_title(r"(b) SOP, $P_T = 15$ dBm ($\rho_J^\star=0$)", loc="left"); axes[1].set_ylim(5e-5, 0.5)
    for ax in axes:
        ax.set_xlabel(r"CSI correlation coefficient, $\rho_c$")
        ax.set_xlim(1.0, 0.0); style_ax(ax)
    axes[0].legend(loc="upper right", fontsize=5.8, ncol=2, borderaxespad=0.2)
    axes[1].legend(loc="lower right", fontsize=6.0)
    save(fig, "fig_outdated_csi")


def fig_validation():
    v = R["validation"]; g = np.array(v["gbar_d_db"]); va = E["validation_af"]; ga = np.array(va["gbar_db"])
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.9))
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    th = dict(color="#2a78d6", lw=1.3); mc = dict(ls="none", marker="o", mfc="white", mec="#eb6834", mew=1.0)
    ax = axes[0, 0]
    ax.plot(g, v["th_asc"], label="Closed form", **th); ax.plot(g, v["sim_asc"], label="Monte Carlo", **mc)
    ax.set_xlabel(r"$\bar\gamma_D$ (dB), $\bar\gamma_E$ = 10 dB"); ax.set_ylabel("ASC (bit/s/Hz)")
    ax.set_title("(a) Single hop, ASC", loc="left")
    ax = axes[0, 1]
    ax.plot(g, v["th_sop"], label="Closed form", **th); ax.plot(g, v["sim_sop"], label="Monte Carlo", **mc)
    ax.set_yscale("log"); ax.set_xlabel(r"$\bar\gamma_D$ (dB), $\bar\gamma_E$ = 10 dB")
    ax.set_ylabel("SOP"); ax.set_title("(b) Single hop, SOP", loc="left")
    ax = axes[1, 0]
    ax.plot(ga, va["th_sop"], label="HD-AF SOP, exact (A.6)", **th)
    ax.plot(ga, va["sim_sop"], label="HD-AF SOP, Monte Carlo", **mc)
    ax.plot(ga, va["th_main_out"], color="#1baf7a", lw=1.1, ls="--", label="S–R–D outage, closed form (A.4)")
    ax.plot(ga, va["sim_main_out"], ls="none", marker="^", mfc="white", mec="#1baf7a", mew=1.0, ms=3.8,
            label="S–R–D outage, Monte Carlo")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel(r"$\bar\gamma$ per hop (dB), eavesdropper links 20 dB weaker")
    ax.set_ylabel("Probability"); ax.set_title("(c) Two-hop HD-AF, outage", loc="left")
    ax = axes[1, 1]
    ax.plot(ga, va["th_asc"], label="HD-AF ASC, exact (A.7)", **th)
    ax.plot(ga, va["sim_asc"], label="HD-AF ASC, Monte Carlo", **mc)
    ax.set_xlabel(r"$\bar\gamma$ per hop (dB), eavesdropper links 20 dB weaker")
    ax.set_ylabel("ASC (bit/s/Hz)"); ax.set_title("(d) Two-hop HD-AF, ASC", loc="left")
    for ax in axes.flat:
        style_ax(ax); ax.legend(fontsize=6.0)
    save(fig, "fig_validation")


# ---------------------------------------------------------------- schematics
NODE = dict(S=("#e8f0fb", "#2a78d6"), R=("#fdf3dc", "#c98500"), D=("#eef0ee", "#52514e"),
            E=("#fde9e8", "#e34948"), C=("#f6f6f4", "#52514e"))
INFO1, INFO2, JAM, RSI = "#0b0b0b", "#2a78d6", "#e34948", "#1baf7a"


def node(ax, x, y, text, kind, w=0.12, h=0.14, fs=7.5, z=3):
    fc, ec = NODE[kind]
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.02",
                       fc=fc, ec=ec, lw=1.0, zorder=z)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=z + 1, linespacing=1.1)
    return p


def link(ax, pa, pb, xa, xb, color, ls="-", lw=1.1, rad=0.0, label=None, lxy=None, fs=6.6, ha="center"):
    a = FancyArrowPatch(xa, xb, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", patchA=pa, patchB=pb, shrinkA=1, shrinkB=1, zorder=2)
    ax.add_patch(a)
    if label:
        ax.text(*lxy, label, fontsize=fs, ha=ha, va="center", color=color, zorder=6)


def blank(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def fig_wiretap():
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.9))
    fig.subplots_adjust(hspace=0.35)
    ax = axes[0]; blank(ax)
    pS = node(ax, 0.14, 0.58, "Source\n(encrypt)", "S", w=0.22, h=0.22)
    pD = node(ax, 0.86, 0.58, "Destination\n(decrypt)", "D", w=0.24, h=0.22)
    pE = node(ax, 0.55, 0.12, "Eavesdropper", "E", w=0.27, h=0.15)
    link(ax, pS, pD, (0.14, 0.58), (0.86, 0.58), INFO1, label="ciphertext $C$", lxy=(0.5, 0.65))
    ax.plot([0.14, 0.14, 0.86, 0.86], [0.69, 0.9, 0.9, 0.69], color=INK2, lw=0.9, ls="--")
    ax.text(0.5, 0.94, "secret key $K$ (secure channel)", ha="center", fontsize=6.6, color=INK2)
    a = FancyArrowPatch((0.40, 0.58), (0.55, 0.12), arrowstyle="-|>", mutation_scale=8, color=JAM, lw=1.1,
                        patchB=pE, shrinkA=0, shrinkB=1, zorder=2)
    ax.add_patch(a)
    ax.text(0.39, 0.33, "same $C$", fontsize=6.6, color=JAM, ha="right")
    ax.text(0.0, 1.04, "(a) Shannon cipher system", fontsize=7.5, transform=ax.transAxes)
    ax = axes[1]; blank(ax)
    pS = node(ax, 0.12, 0.5, "Source\n(wiretap\nencoder)", "S", w=0.2, h=0.3, fs=7)
    pM = node(ax, 0.47, 0.75, "main\nchannel", "C", w=0.18, h=0.2, fs=6.8)
    pW = node(ax, 0.47, 0.25, "wiretap\nchannel", "C", w=0.18, h=0.2, fs=6.8)
    pD = node(ax, 0.86, 0.75, "Destination", "D", w=0.24, h=0.16, fs=7)
    pE = node(ax, 0.86, 0.25, "Eavesdropper", "E", w=0.26, h=0.16, fs=7)
    link(ax, pS, pM, (0.12, 0.5), (0.47, 0.75), INFO1, label="$X^n$", lxy=(0.27, 0.72))
    link(ax, pS, pW, (0.12, 0.5), (0.47, 0.25), INFO1, label="$X^n$", lxy=(0.27, 0.28))
    link(ax, pM, pD, (0.47, 0.75), (0.86, 0.75), INFO1, label="$Y^n$", lxy=(0.645, 0.82))
    link(ax, pW, pE, (0.47, 0.25), (0.86, 0.25), JAM, label="$Z^n$", lxy=(0.645, 0.32))
    ax.text(0.5, -0.04, "no shared key: secrecy from the channel advantage",
            ha="center", fontsize=6.4, color=INK2)
    ax.text(0.0, 1.04, "(b) Wyner wiretap channel", fontsize=7.5, transform=ax.transAxes)
    save(fig, "fig_wiretap_models")


def fig_systems():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.65))
    titles = ["(a) HD-AF and HD-RS", "(b) HD-DAJ and HD-RS-DAJ", "(c) FD-DAJ"]
    subt = ["two phases, no jamming", "two phases, jamming in phase 1", "one phase, RSI at R and D"]
    for i, ax in enumerate(axes):
        blank(ax)
        S, Rr, D, E = (0.09, 0.66), (0.47, 0.66), (0.88, 0.66), (0.67, 0.13)
        if i < 2:
            for off in (0.045, 0.0225):
                node(ax, Rr[0] + off, Rr[1] + off * 1.4, "", "R", z=1)
            ax.text(Rr[0] + 0.03, Rr[1] + 0.2, "$K$ candidates (RS)", ha="center", fontsize=6.2, color="#8a5b00")
        pS = node(ax, *S, "S", "S"); pR = node(ax, *Rr, "R", "R"); pD = node(ax, *D, "D", "D"); pE = node(ax, *E, "E", "E")
        jam = i >= 1
        yo = 0.03 if jam else 0.0
        link(ax, pS, pR, S, Rr, INFO1, label="$x_S$" + (" (ph. 1)" if i < 2 else ""), lxy=(0.28, 0.74))
        link(ax, pR, pD, (Rr[0], Rr[1] + yo), (D[0], D[1] + yo), INFO2,
             label="ph. 2" if i < 2 else "AF", lxy=(0.675, 0.66 + yo + 0.07))
        if jam:
            link(ax, pD, pR, (D[0], D[1] - yo), (Rr[0], Rr[1] - yo), JAM, ls="--",
                 label="$x_J$" + (" (ph. 1)" if i == 1 else ""), lxy=(0.675, 0.66 - yo - 0.07))
            link(ax, pD, pE, D, E, JAM, ls="--", label="$x_J$", lxy=(0.84, 0.38), ha="left")
        link(ax, pR, pE, Rr, E, INFO2, label="$h_{RE}$", lxy=(0.53, 0.37), ha="right")
        link(ax, pS, pE, S, E, INFO1, ls=(0, (1, 1.6)), lw=0.9, rad=0.18, label="$h_{SE}$", lxy=(0.25, 0.24))
        if i == 2:
            for (x, y), lab in ((Rr, r"$\beta P_R$"), (D, r"$\beta P_J$")):
                ax.add_patch(FancyArrowPatch((x - 0.035, y + 0.075), (x + 0.035, y + 0.075), arrowstyle="-|>",
                                             connectionstyle="arc3,rad=-1.4", mutation_scale=6, color=RSI, lw=1.0, zorder=5))
                ax.text(x, y + 0.21, "RSI " + lab, ha="center", fontsize=6.3, color=RSI)
        ax.text(0.0, 1.02, titles[i], fontsize=7.4, transform=ax.transAxes, weight="bold")
        ax.text(0.0, 0.95, subt[i], fontsize=6.6, transform=ax.transAxes, color=INK2)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=INFO1, lw=1.1), Line2D([], [], color=INFO2, lw=1.1),
          Line2D([], [], color=JAM, lw=1.1, ls="--"), Line2D([], [], color=INFO1, lw=0.9, ls=(0, (1, 1.6))),
          Line2D([], [], color=RSI, lw=1.0)]
    fig.legend(hs, ["source transmission", "relay forwarding", "destination jamming",
                    "direct S–E overhearing", "residual self-interference"],
               loc="lower center", ncol=5, fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, -0.05))
    save(fig, "fig_system_models")


def fig_scheme_matrix():
    fig, ax = plt.subplots(figsize=(3.3, 2.05)); blank(ax)
    cols = ["HD,\nno jamming", "HD, destination\njamming", "FD, destination\njamming"]
    rows = ["Fixed\nrelay", "Best of\n$K$ relays"]
    cells = [["HD-AF\n(Sec. 2.2)", "HD-DAJ\n(Sec. 2.3)", "FD-DAJ\n(Sec. 2.4)"],
             ["HD-RS\n(Sec. 2.5)", "HD-RS-DAJ\n(Sec. 2.5)", "not\nbenchmarked"]]
    colors = [["#2a78d6", "#eb6834", "#1baf7a"], ["#eda100", "#e87ba4", "#b4b2ac"]]
    x0, y0, cw, rh = 0.19, 0.02, 0.27, 0.31
    for j, c in enumerate(cols):
        ax.text(x0 + cw * (j + 0.5), y0 + 2 * rh + 0.09, c, ha="center", va="center", fontsize=6.6)
    for i, r in enumerate(rows):
        yy = y0 + (1 - i) * rh
        ax.text(x0 - 0.02, yy + rh / 2, r, ha="right", va="center", fontsize=6.6)
        for j in range(3):
            col = colors[i][j]; grey = col == "#b4b2ac"
            ax.add_patch(FancyBboxPatch((x0 + cw * j + 0.008, yy + 0.015), cw - 0.016, rh - 0.03,
                                        boxstyle="round,pad=0.0,rounding_size=0.02", fc="white", ec=col,
                                        lw=0.7 if grey else 1.2, ls="--" if grey else "-"))
            ax.text(x0 + cw * (j + 0.5), yy + rh / 2, cells[i][j], ha="center", va="center", fontsize=6.6,
                    color=INK2 if grey else "#0b0b0b")
    ax.annotate("", xy=(x0 + 3 * cw, y0 + 2 * rh + 0.2), xytext=(x0, y0 + 2 * rh + 0.2),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    ax.text(x0 + 1.5 * cw, y0 + 2 * rh + 0.255, "more suppression and spectral efficiency, more hardware",
            ha="center", fontsize=5.8, color=INK2)
    save(fig, "fig_scheme_matrix")


def fig_taxonomy():
    fig, ax = plt.subplots(figsize=(6.9, 3.2)); blank(ax)
    cx, cy = 0.5, 0.56
    pc = FancyBboxPatch((cx - 0.12, cy - 0.075), 0.24, 0.15, boxstyle="round,pad=0.0,rounding_size=0.02",
                        fc="#1f3b5c", ec="#1f3b5c", zorder=3)
    ax.add_patch(pc)
    ax.text(cx, cy, "Secure cooperative\nrelaying", ha="center", va="center", fontsize=8.5, color="white",
            weight="bold", zorder=4)
    boxes = [
        ((0.16, 0.86), "Protocol", "AF / DF / hybrid;\nHD / FD; one- / two-way", "Sec. 2, 5.4"),
        ((0.84, 0.86), "Diversity", "relay, antenna, link, and\nsource selection; buffering", "Sec. 5.1"),
        ((0.15, 0.22), "Security assistance", "destination / cooperative jamming,\nartificial noise, covert transmission,\nuntrusted-relay countermeasures", "Sec. 5.1, 5.7, 6.2"),
        ((0.85, 0.22), "5G/B5G integration", "NCR / IAB, NOMA, SWIPT / EH,\nUAV relays, RIS / STAR-RIS,\nISAC, NTN", "Sec. 1.1, 5.2 to 5.8"),
        ((0.5, 0.14), "Intelligence and constraints", "DRL, eavesdropper-CSI uncertainty,\nfinite blocklength, energy, hardware", "Sec. 5.1, 5.4, 6"),
    ]
    for (x, y), t, body, sec in boxes:
        w, h = 0.29, 0.25
        pb = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.02",
                            fc="white", ec="#9a9893", lw=0.8, zorder=3)
        ax.add_patch(pb)
        ax.text(x, y + h / 2 - 0.04, t, ha="center", va="center", fontsize=7.8, weight="bold", zorder=4)
        ax.text(x, y - 0.01, body, ha="center", va="center", fontsize=6.5, linespacing=1.15, zorder=4)
        ax.text(x, y - h / 2 + 0.03, sec, ha="center", va="center", fontsize=6.0, color=INK2, zorder=4)
        ax.add_patch(FancyArrowPatch((cx, cy), (x, y), arrowstyle="-|>", mutation_scale=8, color="#52514e",
                                     lw=0.7, patchA=pc, patchB=pb, shrinkA=1, shrinkB=1, zorder=2))
    save(fig, "fig_taxonomy")


if __name__ == "__main__":
    fig_asc(); fig_sop(); x = fig_rsi(); fig_rho(); fig_csi(); fig_eve_pos(); fig_outdated(); fig_validation()
    fig_wiretap(); fig_systems(); fig_scheme_matrix(); fig_taxonomy()
    print("RSI crossovers:", x)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
