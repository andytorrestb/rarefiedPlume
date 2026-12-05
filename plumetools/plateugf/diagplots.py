"""The three figures of a matched Cai / free-twin / plate comparison.

Drawn by :func:`plumetools.plateugf.diagnostics.compare` from its own tables;
each is written as PNG (300 dpi) and PDF in the repository's figure style
(:data:`plumetools.cai2012ugf.familyplots.STYLE`).

    angular-vs-radius     dm/dOmega vs theta, one panel per hemisphere radius: free
                          twin, plate run (outward solid, inward dashed) and Cai;
                          theta50 / theta90 ticks; lower strip free/Cai
    spanwise-cumulative   F_n(<s)/F_half vs s/(L/2) along y and z, sim vs Cai,
                          with the arm M_half/F_half marked
    plate-budget          arrival fractions (Cai, free x = H, plate incident) and
                          ln(Q/Q_C) = ln(mdot/mdot_C) + ln(e/e_C)

Colours: Okabe-Ito blue (free twin) and vermillion (plate run), validated for
colour-vision deficiency; Cai is black. Every series is in the legend.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plumetools.cai2012ugf.familyplots import STYLE  # noqa: E402

plt.rcParams.update(STYLE)

FREE = "#0072B2"
PLATE = "#D55E00"
CAI = "k"
SOURCE_COLOUR = {"free": FREE, "plate": PLATE}
SOURCE_LABEL = {"free": "USP–DSMC, free twin", "plate": "USP–DSMC, plate"}


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out.with_suffix(".png")


def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def angular_vs_radius(df: pd.DataFrame, scalars: dict, out: Path) -> Path:
    """``df``: rows of :func:`diagnostics.angular` with a ``case`` column (free|plate);
    ``scalars``: ``{"free": {R: {...}}, "plate": {...}}`` (theta50/theta90)."""
    radii = sorted(df["R_m"].unique())
    n = len(radii)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n + 0.6, 3.6), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    for c, R in enumerate(radii):
        ax, strip = axes[0, c], axes[1, c]
        key = f"{R:g}"
        cai_drawn = False
        for case in ("free", "plate"):
            d = df[(df["R_m"] == R) & (df["case"] == case)]
            if d.empty:
                continue
            th = 0.5 * (d["theta_lo"] + d["theta_hi"]).to_numpy()
            colour = SOURCE_COLOUR[case]
            ax.plot(th, d["dmdOmega_out"], "-", color=colour)
            if case == "plate":
                ax.plot(th, d["dmdOmega_in"], "--", color=colour, lw=0.8)
            if not cai_drawn and np.isfinite(d["dmdOmega_cai"]).any():
                ax.plot(th, d["dmdOmega_cai"], "-", color=CAI, lw=0.8)
                cai_drawn = True
            if case == "free":
                ratio = d["dmdOmega_out"].to_numpy() / d["dmdOmega_cai"].to_numpy()
                strip.plot(th, ratio, "-", color=FREE)
            s = scalars.get(case, {}).get(key, {})
            for name, ls in (("theta50", "-"), ("theta90", ":")):
                if _finite(s.get(name)):
                    ax.axvline(s[name], color=colour, ls=ls, lw=0.6)
        s_free = scalars.get("free", {}).get(key, {})
        for name, ls in (("theta50_cai", "-"), ("theta90_cai", ":")):
            if _finite(s_free.get(name)):
                ax.axvline(s_free[name], color=CAI, ls=ls, lw=0.6)
        if not cai_drawn:
            strip.text(0.5, 0.5, "no Cai reference", ha="center", va="center",
                       transform=strip.transAxes, color="0.4", fontsize=8)
            strip.set_yticks([])
        ax.set_yscale("log")
        ax.set_title(rf"$R = {R:g}$ m", fontsize=9)
        strip.axhline(1.0, color="0.5", lw=0.5)
        strip.set_xlabel(r"$\theta$ [deg]")
        strip.set_xlim(0, float(df["theta_hi"].max()))
        if c == 0:
            ax.set_ylabel(r"$\mathrm{d}\dot m/\mathrm{d}\Omega$ [kg s$^{-1}$ sr$^{-1}$]")
            strip.set_ylabel("free/Cai")
    handles = [Line2D([], [], color=FREE, label=SOURCE_LABEL["free"]),
               Line2D([], [], color=PLATE, label=SOURCE_LABEL["plate"] + " (out)"),
               Line2D([], [], color=PLATE, ls="--", lw=0.8, label=SOURCE_LABEL["plate"] + " (in)"),
               Line2D([], [], color=CAI, lw=0.8, label="Cai"),
               Line2D([], [], color="0.4", lw=0.6, label=r"$\theta_{50}$"),
               Line2D([], [], color="0.4", ls=":", lw=0.6, label=r"$\theta_{90}$")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04))
    return _save(fig, out)


def spanwise_cumulative(df: pd.DataFrame, scalars: dict, out: Path) -> Path:
    """``df``/``scalars``: :func:`diagnostics.spanwise` (or ``spanwise_bands``)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, axis in zip(axes, ("y", "z")):
        d = df[df["axis"] == axis]
        s = scalars.get(axis, {})
        if d.empty:
            continue
        half = float(d["s_m"].max())
        ax.plot(d["s_m"] / half, d["cumfrac_sim"], "-", color=PLATE)
        if np.isfinite(d["cumfrac_cai"]).any():
            ax.plot(d["s_m"] / half, d["cumfrac_cai"], "-", color=CAI, lw=0.8)
        for key, colour in (("arm", PLATE), ("arm_cai", CAI)):
            if _finite(s.get(key)):
                ax.axvline(s[key] / half, color=colour, ls="--", lw=0.6)
        ax.set_xlabel(rf"${axis}/(L_{axis}/2)$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"along {axis}" + (" (bands)" if s.get("source") == "bands" else ""), fontsize=9)
    axes[0].set_ylabel(r"$F_n(<s)/F_{\mathrm{half}}$")
    handles = [Line2D([], [], color=PLATE, label=SOURCE_LABEL["plate"]),
               Line2D([], [], color=CAI, lw=0.8, label="Cai"),
               Line2D([], [], color="0.4", ls="--", lw=0.6, label=r"arm $M_{\mathrm{half}}/F_{\mathrm{half}}$")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    return _save(fig, out)


def plate_budget(capture: dict, heat: dict, out: Path, *, first: dict | None = None) -> Path:
    """Left: arrival fractions; middle: the log decomposition of the heat ratio;
    with first hits (history v2), the first-hit arrival bar and a right panel of
    net energy per kg delivered: Cai, first hits, repeat hits."""
    ncols = 3 if first else 2
    fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 2.8),
                             gridspec_kw={"width_ratios": [1, 1.2, 1][:ncols], "wspace": 0.5})
    left, right = axes[0], axes[1]
    bars = [("Cai", capture.get("f_cai"), None, CAI, None),
            ("free, $x=H$", capture.get("f_free_fwd"), capture.get("f_free_fwd_sem"), FREE, None),
            ("plate, incident", capture.get("f_plate_inc"), capture.get("f_plate_inc_sem"), PLATE, None)]
    if first:
        bars.append(("plate, first hits", first.get("f_first_up"), first.get("f_first_up_sem"),
                     "white", PLATE))
    for i, (_, v, e, colour, edge) in enumerate(bars):
        if _finite(v):
            left.bar(i, v, width=0.6, color=colour, edgecolor=edge or colour, hatch="//" if edge else None,
                     yerr=e if _finite(e) else None, capsize=2, error_kw={"lw": 0.6})
    left.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=15)
    left.set_ylabel(r"$\dot m_{\mathrm{arr}}/\dot m_{\mathrm{inj}}$")
    left.set_title("arrival fraction", fontsize=9)

    terms = [(r"$\ln(\dot m/\dot m_C)$", heat.get("ln_ratio_mdot")),
             (r"$\ln(e/e_C)$", heat.get("ln_ratio_e")),
             (r"$\ln(Q/Q_C)$", heat.get("ln_ratio_Q"))]
    finite = [(label, v) for label, v in terms if _finite(v)]
    if finite:
        right.barh(range(len(finite)), [v for _, v in finite], height=0.6,
                   color=[PLATE, PLATE, "0.35"][: len(finite)])
        right.set_yticks(range(len(finite)), [label for label, _ in finite])
        right.axvline(0.0, color="0.5", lw=0.5)
        right.invert_yaxis()
    else:
        right.text(0.5, 0.5, "no Cai reference", ha="center", va="center",
                   transform=right.transAxes, color="0.4")
        right.set_yticks([])
        right.set_xticks([])
    right.set_title(r"heat ratio, upstream face", fontsize=9)
    if first:
        energy = axes[2]
        items = [("Cai", first.get("e_cai"), CAI, None), ("first hits", first.get("e_first"), "white", PLATE),
                 ("repeat hits", first.get("e_repeat"), PLATE, None)]
        for i, (_, v, colour, edge) in enumerate(items):
            if _finite(v):
                energy.bar(i, v / 1e3, width=0.6, color=colour, edgecolor=edge or colour,
                           hatch="//" if edge else None)
        energy.set_xticks(range(len(items)), [it[0] for it in items], rotation=15)
        energy.set_ylabel("net energy per kg [kJ/kg]")
        energy.set_title("energy delivered per kg, upstream face", fontsize=9)
    return _save(fig, out)
