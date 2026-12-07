"""The three figures of a matched Cai / free-twin / plate comparison.

Drawn by :func:`plumetools.plateugf.diagnostics.compare` from its own tables;
each is written as PNG (300 dpi) and PDF in the repository's figure style
(:data:`plumetools.cai2012ugf.familyplots.STYLE`).

    angular-vs-radius     dm/dOmega vs theta, one panel per hemisphere radius: free
                          twin, plate run (outward solid, inward dashed) and Cai;
                          theta50 / theta90 ticks; lower strip free/Cai
    spanwise-cumulative   F_n(<s)/F_half vs s/(L/2) along y and z, sim vs Cai,
                          with the arm M_half/F_half marked
    plate-budget          arrival fractions (Cai, free x = H, plate incident, plate
                          first hits) and ln(Q/Q_C) = ln(mdot/mdot_C) + ln(e/e_C);
                          energy per kg (Cai, first, repeat hits) with history v2
    geometry-density      n/n0 on the two symmetry planes, free twin and plate case,
                          with the sphere arcs, the plate, the virtual plate, the exit
    sphere-profiles       n, U_r, T, Ma, Kn against theta on each sphere, both planes
    sphere4-maps          the same fields over theta x azimuth on the largest sphere
    cone-section          the circles a theta cone cuts on the spheres: rings seen
                          down the axis (n), and n, U_r, T, Kn around each circle
    sphere-3d-<field>     the spheres in 3-D, the modelled quarter mirrored to the
                          forward half, nested and cut open towards the viewer
    sphere-quarters-<field>  each sphere alone, the modelled quarter only
    ray-profiles          n, U_r, U_theta, U_perp, alpha, T along rays from the
                          nozzle at fixed theta, free twin, plate case and Cai
    ray-family-plate/-free  the ray profiles of every Kn case over Cai's (y-plane), one per kind
    loads-vs-time         each plate load vs time: block and running means, settling
                          time, steady mean +/- 2 SEM, Cai; and its convergence
    loads-time-family     every Kn case's plate loads over their steady means vs
                          t/t_transit
    sphere-family         n, U_r, T over Cai's against theta on each sphere, every
                          Kn case (plate solid, free dashed)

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


def angular_vs_radius(df: pd.DataFrame, scalars: dict, out: Path, *, d_e: float | None = None) -> Path:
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
        ax.set_title(rf"$R = {R:g}$ m" + (rf" ({R / d_e:g} $D_e$)" if d_e else ""), fontsize=9)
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


# --------------------------------------------------------------------------- #
# where the spheres are, and the gas on them
# --------------------------------------------------------------------------- #

def geometry_density(free: dict, plate: dict, geom: dict, out: Path) -> Path:
    """n/n0 on the symmetry planes (cell values, as viz draws them) with the sphere
    arcs, the plate (plate case), the virtual plate (free twin) and the nozzle exit.
    ``geom``: radii, plate = (x0, x1, half_y, half_z), virtual = (x, half_y, half_z),
    nozzle_radius, n0."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from plumetools.plateugf.viz import touching
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    norm = LogNorm(1e-7, 1.0)
    image = None
    theta = np.radians(np.linspace(0.0, 90.0, 91))
    for row, (name, data) in enumerate((("free", free), ("plate", plate))):
        c, v = data["C"], data["V"]
        n = np.clip(np.asarray(data["fields"]["n"], float) / geom["n0"], 1e-7, 1.0)
        for col, (axis, other, label, half) in enumerate(((2, 1, "y", 2), (1, 2, "z", 3))):
            ax = axes[row, col]
            cells = touching(c, v, axis)
            if int(cells.sum()) >= 3:
                image = ax.tripcolor(c[cells, 0], c[cells, other], n[cells], norm=norm,
                                     cmap="viridis", shading="gouraud", rasterized=True)
            for R in geom["radii"]:
                ax.plot(R * np.cos(theta), R * np.sin(theta), color="w", lw=0.9)
                ax.text(R * np.cos(np.radians(60)), R * np.sin(np.radians(60)), f"{R:g} m",
                        color="w", fontsize=7, ha="left", va="bottom")
            if name == "plate" and geom.get("plate"):
                x0, x1 = geom["plate"][:2]
                ax.add_patch(Rectangle((x0, 0.0), x1 - x0, geom["plate"][half], facecolor="0.85",
                                       edgecolor="k", lw=0.8))
            if name == "free" and geom.get("virtual"):
                x = geom["virtual"][0]
                ax.plot([x, x], [0.0, geom["virtual"][half - 1]], color="w", ls="--", lw=0.9)
            ax.plot([0.0, 0.0], [0.0, geom["nozzle_radius"]], color="r", lw=2.0)
            ax.set_xlim(float(c[:, 0].min()), float(c[:, 0].max()))
            # the spheres, not the whole 19 m half-width, fill the panel
            ax.set_ylim(0.0, min(float(c[:, other].max()), max(6.0, 1.5 * max(geom["radii"]))))
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("x [m]")
            ax.set_ylabel(f"{label} [m]")
            ax.set_title(f"{SOURCE_LABEL[name]}, {'z' if axis == 2 else 'y'} = 0", fontsize=9)
    if image is not None:
        fig.colorbar(image, ax=axes, label=r"$n/n_0$", shrink=0.8)
    return _save(fig, out)


def _profile_lines(ax, df, key, colour, *, cai: bool):
    for plane, ls in (("y", "-"), ("z", "--")):
        d = df[df["plane"] == plane]
        if cai:
            if f"{key}_cai" in d:
                ax.plot(d["theta"], d[f"{key}_cai"], color=CAI, ls=ls, lw=0.9)
        else:
            ax.plot(d["theta"], d[key], color=colour, ls=ls, lw=1.1)


def sphere_profiles(free: pd.DataFrame, plate: pd.DataFrame, out: Path) -> Path:
    """Rows: the fields; columns: the spheres; free twin, plate case, Cai; solid in
    the y-plane (z = 0), dashed in the z-plane (y = 0)."""
    from plumetools.plateugf.spherefields import FIELDS
    radii = sorted(free["radius"].unique())
    fig, axes = plt.subplots(len(FIELDS), len(radii), figsize=(2.6 * len(radii), 1.7 * len(FIELDS)),
                             sharex=True, squeeze=False, constrained_layout=True)
    for c, R in enumerate(radii):
        for r, (key, label, log) in enumerate(FIELDS):
            ax = axes[r, c]
            _profile_lines(ax, free[free["radius"] == R], key, FREE, cai=False)
            _profile_lines(ax, plate[plate["radius"] == R], key, PLATE, cai=False)
            _profile_lines(ax, free[free["radius"] == R], key, CAI, cai=True)
            if log:
                ax.set_yscale("log")
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(rf"$R = {R:g}$ m", fontsize=9)
            if r == len(FIELDS) - 1:
                ax.set_xlabel(r"$\theta$ [deg]")
    handles = [Line2D([], [], color=FREE, label=SOURCE_LABEL["free"]),
               Line2D([], [], color=PLATE, label=SOURCE_LABEL["plate"]),
               Line2D([], [], color=CAI, label="Cai"),
               Line2D([], [], color="0.4", ls="-", label="y-plane (z = 0)"),
               Line2D([], [], color="0.4", ls="--", label="z-plane (y = 0)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=7, frameon=False)
    return _save(fig, out)


#: sphere4-maps shows plate − free (not plate/free) for these, on ± this scale.
DIFF_SCALE = {"U_r": 300.0, "U_theta": 300.0, "U_perp": 300.0, "alpha": 45.0}


def sphere4_maps(free: dict, plate: dict, out: Path) -> Path:
    """Rows: the fields; columns: free twin, plate case, plate/free; over azimuth φ
    (0 = y-plane, 90 = z-plane) and polar angle θ on one sphere."""
    from matplotlib.colors import LogNorm, Normalize
    from plumetools.plateugf.spherefields import FIELDS
    fig, axes = plt.subplots(len(FIELDS), 3, figsize=(7.6, 1.9 * len(FIELDS)), squeeze=False,
                             constrained_layout=True)
    phi, theta = free["phi"], free["theta"]
    for r, (key, label, log) in enumerate(FIELDS):
        a, b = np.asarray(free[key], float), np.asarray(plate[key], float)
        both = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
        pos = both[both > 0]
        if log and pos.size:
            norm = LogNorm(pos.min(), pos.max())
        else:
            norm = Normalize(*(np.nanmin(both), np.nanmax(both)) if both.size else (0, 1))
        for c, values in enumerate((a, b)):
            im = axes[r, c].pcolormesh(phi, theta, np.ma.masked_invalid(values), norm=norm,
                                       cmap="viridis", shading="nearest", rasterized=True)
        fig.colorbar(im, ax=axes[r, :2], label=label, shrink=0.9)
        diff = key in DIFF_SCALE
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = b - a if diff else np.where((a > 0) & np.isfinite(b), b / a, np.nan)
        rnorm = Normalize(-DIFF_SCALE[key], DIFF_SCALE[key]) if diff else LogNorm(0.1, 10.0)
        im = axes[r, 2].pcolormesh(phi, theta, np.ma.masked_invalid(ratio), norm=rnorm, cmap="RdBu_r",
                                   shading="nearest", rasterized=True)
        fig.colorbar(im, ax=axes[r, 2], label=("plate − free " + ("[deg]" if key == "alpha" else "[m/s]"))
                     if diff else "plate/free",
                     shrink=0.9)
    for c, title in enumerate((SOURCE_LABEL["free"], SOURCE_LABEL["plate"], "plate vs free")):
        axes[0, c].set_title(title, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(r"azimuth $\varphi$ [deg] (0 = y-plane)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\theta$ [deg]")
    return _save(fig, out)


def _full_circle(phi: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The modelled quarter (φ from +y to +z) mirrored across both symmetry planes
    to the whole circle: angle from +y, counter-clockwise towards +z, in degrees."""
    phi, values = np.asarray(phi, float), np.asarray(values, float)
    ang = np.concatenate([phi, 180.0 - phi[::-1], 180.0 + phi, 360.0 - phi[::-1]])
    val = np.concatenate([values, values[::-1], values, values[::-1]])
    keep = np.r_[True, np.diff(ang) > 1e-9]
    return ang[keep], val[keep]


def cone_section(free: pd.DataFrame, plate: pd.DataFrame, theta: float, out: Path) -> Path:
    """Top: the circles a cone of half-angle θ cuts on each sphere, seen down the
    nozzle axis (y right, z up), as rings coloured by n, free twin and plate case
    on one colour scale. Bottom: n, U_r, T, Kn against azimuth around each circle,
    plate solid, free dashed, Cai dotted; one colour per radius."""
    from matplotlib.colors import LogNorm
    radii = sorted(free["radius"].unique())
    fig = plt.figure(figsize=(9.0, 6.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0])
    rings = [fig.add_subplot(grid[0, 0:2], projection="polar"),
             fig.add_subplot(grid[0, 2:4], projection="polar")]
    n_all = np.concatenate([np.asarray(d["n"], float) for d in (free, plate)])
    pos = n_all[np.isfinite(n_all) & (n_all > 0)]
    norm = LogNorm(pos.min(), pos.max()) if pos.size else LogNorm(1.0, 10.0)
    width = 0.35 * min(np.diff([0.0] + [R * math.sin(math.radians(theta)) for R in radii]))
    im = None
    for ax, (name, df) in zip(rings, (("free", free), ("plate", plate))):
        for R in radii:
            d = df[df["radius"] == R]
            ang, val = _full_circle(d["phi"].to_numpy(), d["n"].to_numpy())
            mid = np.radians(ang)
            edges = np.concatenate([[mid[0] - 0.5 * (mid[1] - mid[0])], 0.5 * (mid[1:] + mid[:-1]),
                                    [mid[-1] + 0.5 * (mid[-1] - mid[-2])]])
            r = R * math.sin(math.radians(theta))
            im = ax.pcolormesh(edges, [r - width, r + width], np.ma.masked_invalid(val[None, :]),
                               norm=norm, cmap="viridis", shading="flat", rasterized=True)
            ax.text(math.radians(45.0), r + width, f"{R:g} m", fontsize=7, color="0.2")
        ax.set_ylim(0.0, max(radii) * math.sin(math.radians(theta)) + 2 * width)
        ax.set_xticks(np.radians([0, 90, 180, 270]), ["+y", "+z", "−y", "−z"])
        ax.set_yticklabels([])
        ax.set_title(f"{SOURCE_LABEL[name]}, θ = {theta:g}°", fontsize=9)
    fig.colorbar(im, ax=rings, label="n [m$^{-3}$]", shrink=0.8)
    colours = plt.cm.viridis(np.linspace(0.0, 0.8, len(radii)))
    for c, (key, label, log) in enumerate((("n", "n [m$^{-3}$]", True), ("U_r", "$U_r$ [m/s]", False),
                                           ("T", "$T_{tr}$ [K]", False), ("Kn", "Kn$_{GLL}$", True))):
        ax = fig.add_subplot(grid[1, c])
        for colour, R in zip(colours, radii):
            p, f = plate[plate["radius"] == R], free[free["radius"] == R]
            ax.plot(p["phi"], p[key], color=colour, lw=1.2)
            ax.plot(f["phi"], f[key], color=colour, lw=1.0, ls="--")
            if f"{key}_cai" in f:
                ax.plot(f["phi"], f[f"{key}_cai"], color=colour, lw=0.8, ls=":")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(r"azimuth $\varphi$ [deg]")
        ax.set_ylabel(label)
        ax.set_xticks([0, 45, 90])
    handles = ([Line2D([], [], color=c, label=f"R = {R:g} m") for c, R in zip(colours, radii)]
               + [Line2D([], [], color="0.3", ls="-", label="plate"),
                  Line2D([], [], color="0.3", ls="--", label="free twin"),
                  Line2D([], [], color="0.3", ls=":", label="Cai")])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7, frameon=False)
    return _save(fig, out)


#: 3-D view: camera elevation and azimuth [deg]; the quarter facing it is cut away.
VIEW = (20.0, -120.0)
_QUARTERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))      # (sign y, sign z)
_CUT = (-1, 1)                                         # faces the camera at VIEW


def _edges(centres: np.ndarray, lo: float, hi: float) -> np.ndarray:
    c = np.asarray(centres, float)
    mid = 0.5 * (c[1:] + c[:-1])
    first = c[0] - (mid[0] - c[0]) if c.size > 1 else c[0] - 1.0
    last = c[-1] + (c[-1] - mid[-1]) if c.size > 1 else c[-1] + 1.0
    return np.clip(np.concatenate([[first], mid, [last]]), lo, hi)


def _field_norm(maps: list[dict], key: str):
    """One colour scale for every sphere and both cases: log for n and Kn, linear
    otherwise; 1st-99th percentile so a few noisy cells do not set it."""
    from matplotlib.colors import LogNorm, Normalize
    from plumetools.plateugf.spherefields import FIELDS
    log = dict((k, lg) for k, _, lg in FIELDS)[key]
    v = np.concatenate([np.asarray(m[key], float).ravel() for m in maps])
    v = v[np.isfinite(v) & ((v > 0) if log else True)]
    if not v.size:
        return LogNorm(1.0, 10.0) if log else Normalize(0.0, 1.0)
    lo, hi = np.percentile(v, [1.0, 99.0])
    hi = hi if hi > lo else lo * 1.0001 + 1e-30
    return LogNorm(lo, hi) if log else Normalize(lo, hi)


def _draw_sphere(ax, smap: dict, radius: float, key: str, norm, quarters) -> None:
    th = np.radians(_edges(smap["theta"], 0.0, 90.0))[:, None]
    ph = np.radians(_edges(smap["phi"], 0.0, 90.0))[None, :]
    x = radius * np.cos(th) + 0.0 * ph
    y = radius * np.sin(th) * np.cos(ph)
    z = radius * np.sin(th) * np.sin(ph)
    rgba = plt.cm.viridis(norm(np.ma.masked_invalid(np.asarray(smap[key], float))))
    rgba[~np.isfinite(np.asarray(smap[key], float))] = (0.85, 0.85, 0.85, 0.35)
    colours = np.zeros(x.shape + (4,))
    colours[:-1, :-1] = rgba
    for sy, sz in quarters:
        ax.plot_surface(x, sy * y, sz * z, facecolors=colours, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False, rasterized=True)


def _draw_plate(ax, geom: dict, lim: float, quarter_only: bool) -> None:
    if not geom.get("plate"):
        return
    x0, _, hy, hz = geom["plate"]
    ly, lz = min(hy, lim), min(hz, lim)
    ys = np.array([0.0 if quarter_only else -ly, ly])
    zs = np.array([0.0 if quarter_only else -lz, lz])
    # an outline, not a filled face: mplot3d has no true depth test, so a face at
    # x = 5 m would paint over spheres that lie in front of it
    ax.plot([x0] * 5, ys[[0, 1, 1, 0, 0]], zs[[0, 0, 1, 1, 0]], color="0.35", lw=1.2)
    ax.text(x0, ys[0], zs[1] * 1.05, "plate", fontsize=7, color="0.3")


def _style_3d(ax, xlim, lim, quarter_only):
    lo = 0.0 if quarter_only else -lim
    ax.set_xlim(*xlim)
    ax.set_ylim(lo, lim)
    ax.set_zlim(lo, lim)
    ax.set_box_aspect((xlim[1] - xlim[0], lim - lo, lim - lo))
    ax.view_init(*VIEW)
    ax.set_xlabel("x [m]", labelpad=-2)
    ax.set_ylabel("y [m]", labelpad=-2)
    ax.set_zlabel("z [m]", labelpad=-2)
    ax.tick_params(labelsize=6, pad=0)


def _label(key: str) -> str:
    from plumetools.plateugf.spherefields import FIELDS
    return dict((k, lab) for k, lab, _ in FIELDS)[key]


def sphere_3d(free: dict, plate: dict, geom: dict, key: str, out: Path) -> Path:
    """The spheres nested in 3-D, coloured by ``key``: the modelled quarter mirrored
    across y = 0 and z = 0 to the forward half, the quarter facing the viewer cut
    away; nozzle axis and plate (clipped to the view). ``free``/``plate``: radius ->
    :func:`plumetools.plateugf.spherefields.sphere_map`. Grey: no sample."""
    from matplotlib.cm import ScalarMappable
    radii = sorted(free)
    norm = _field_norm([m for d in (free, plate) for m in d.values()], key)
    lim = 1.1 * max(radii)
    xlim = (0.0, max(lim, (geom["plate"][0] + 0.3) if geom.get("plate") else lim))
    fig = plt.figure(figsize=(10.0, 5.0), constrained_layout=True)
    axes = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    keep = [q for q in _QUARTERS if q != _CUT]
    for ax, (name, maps) in zip(axes, (("free", free), ("plate", plate))):
        for R in radii:
            _draw_sphere(ax, maps[R], R, key, norm, keep)
        ax.plot([0.0, xlim[1]], [0, 0], [0, 0], color="k", lw=0.8, ls="--")
        _draw_plate(ax, geom, lim, quarter_only=False)
        _style_3d(ax, xlim, lim, quarter_only=False)
        ax.set_title(f"{SOURCE_LABEL[name]}: R = {', '.join(f'{R:g}' for R in radii)} m", fontsize=9)
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes, label=_label(key), shrink=0.7)
    return _save(fig, out)


def sphere_quarters(free: dict, plate: dict, geom: dict, key: str, out: Path) -> Path:
    """Each sphere alone, the modelled quarter only (as simulated), coloured by
    ``key`` on one scale; rows free twin and plate case. The plate is drawn where
    it falls inside the panel, otherwise its position is noted."""
    from matplotlib.cm import ScalarMappable
    radii = sorted(free)
    norm = _field_norm([m for d in (free, plate) for m in d.values()], key)
    fig = plt.figure(figsize=(3.3 * len(radii), 6.4), constrained_layout=True)
    axes = []
    for r, (name, maps) in enumerate((("free", free), ("plate", plate))):
        for c, R in enumerate(radii):
            ax = fig.add_subplot(2, len(radii), r * len(radii) + c + 1, projection="3d")
            axes.append(ax)
            lim = 1.1 * R
            _draw_sphere(ax, maps[R], R, key, norm, [(1, 1)])
            if geom.get("plate") and geom["plate"][0] <= lim:
                _draw_plate(ax, geom, lim, quarter_only=True)
            elif geom.get("plate"):
                ax.text2D(0.02, 0.95, f"plate at x = {geom['plate'][0]:g} m (beyond view)", transform=ax.transAxes,
                          fontsize=6, color="0.3")
            _style_3d(ax, (0.0, lim), lim, quarter_only=True)
            ax.set_title(f"{SOURCE_LABEL[name]}, R = {R:g} m", fontsize=8)
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes, label=_label(key), shrink=0.6)
    return _save(fig, out)


def _family_row(key: str, d: pd.DataFrame, ang: pd.DataFrame, radius: float, kind: str,
                raw: bool = False):
    """θ and the plotted quantity of one row of ``sphere-family`` (None when the
    columns are missing, e.g. profiles written before the flow angle)."""
    if key == "flux":
        a = ang[(ang["case"] == kind) & (ang["R_m"] == radius)].sort_values("theta_lo")
        if a.empty:
            return None
        if raw:
            return (0.5 * (a["theta_lo"] + a["theta_hi"]).to_numpy(), a["dmdOmega_out"].to_numpy(),
                    a["dmdOmega_cai"].to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            y = a["dmdOmega_out"].to_numpy() / a["dmdOmega_cai"].to_numpy()
        return 0.5 * (a["theta_lo"] + a["theta_hi"]).to_numpy(), y
    if key not in d or f"{key}_cai" not in d:
        return None
    if raw:
        return d["theta"].to_numpy(), d[key].to_numpy(), d[f"{key}_cai"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (d[key] - d[f"{key}_cai"]).to_numpy() if key == "alpha" else (d[key] / d[f"{key}_cai"]).to_numpy()
    if key == "U_perp":                       # Cai's U_perp -> 0 on the axis: a ratio of noise
        y = np.where(d["theta"].to_numpy() < UPERP_MIN_THETA, np.nan, y)
    return d["theta"].to_numpy(), y


#: Below this θ [deg] the U_perp ratio is not drawn (both speeds tend to 0).
UPERP_MIN_THETA = 5.0

#: sphere-family rows: key, label, log axis, Cai's reference value.
FAMILY_ROWS = (("n", r"$n / n_\mathrm{Cai}$", True, 1.0),
               ("U_r", r"$U_r / U_{r,\mathrm{Cai}}$", False, 1.0),
               ("U_perp", r"$U_\perp / U_{\perp,\mathrm{Cai}}$", False, 1.0),
               ("alpha", r"$\alpha - \alpha_\mathrm{Cai}$ [deg]", False, 0.0),
               ("T", r"$T_{tr} / T_\mathrm{Cai}$", False, 1.0),
               ("flux", r"$\dot m''_\mathrm{out} / \dot m''_\mathrm{Cai}$", True, 1.0))


def sphere_family(cases: dict, out: Path, kind: str = "plate", raw: bool = False) -> Path:
    """Columns: the spheres; rows n, U_r, U_⊥ over Cai's, the flow angle minus
    Cai's (positive = bending away from the axis more than Cai), T over Cai's, and
    the outward mass flux per steradian over Cai's (angular tally: how wide the
    plume spreads). One colour per Kn case (sequential in log Kn), plate solid,
    free twin dashed; dotted = Cai. In the plate case the velocities are the mean
    of outgoing and reflected gas where both are present.
    One ``kind`` per figure ("plate" or "free"); ``raw``: values in units, each
    Kn's Cai profile dotted in its colour.
    ``cases``: :func:`plumetools.plateugf.spherefamily.load`."""
    radii = sorted({float(r) for c in cases.values() for r in c["profiles"]["radius"].unique()})
    kns = np.log10([c["kn"] for c in cases.values()])
    span = (kns.max() - kns.min()) or 1.0
    colours = {name: plt.cm.viridis(0.85 * (math.log10(c["kn"]) - kns.min()) / span)
               for name, c in cases.items()}
    rows = SPHERE_RAW_ROWS if raw else FAMILY_ROWS
    fig, axes = plt.subplots(len(rows), len(radii), figsize=(2.7 * len(radii), 1.75 * len(rows)),
                             sharex=True, squeeze=False, constrained_layout=True)
    for name, c in cases.items():
        prof, ang = c["profiles"], c["angular"]
        for j, R in enumerate(radii):
            d = prof[(prof["case"] == kind) & (prof["radius"] == R)].sort_values("theta")
            for i, (key, _, _, _) in enumerate(rows):
                got = _family_row(key, d, ang, R, kind, raw=raw)
                if got is None:
                    continue
                x, y = got[0], got[1]
                axes[i, j].plot(x, np.where(np.isfinite(y), y, np.nan), color=colours[name], ls="-", lw=1.1)
                if raw:
                    axes[i, j].plot(x, got[2], color=colours[name], ls=":", lw=1.0)
    for j, R in enumerate(radii):
        axes[0, j].set_title(rf"$R = {R:g}$ m", fontsize=9)
        axes[-1, j].set_xlabel(r"$\theta$ [deg]")
        for i, (_, label, log, ref) in enumerate(rows):
            if ref is not None:
                axes[i, j].axhline(ref, color=CAI, lw=0.7, ls=":")
            if log:
                axes[i, j].set_yscale("log")
            if j == 0:
                axes[i, j].set_ylabel(label, fontsize=8)
    handles = ([Line2D([], [], color=colours[n], label=n.replace("Kn", "Kn = ").replace("p", "."))
                for n in cases]
               + [Line2D([], [], color=CAI, ls=":", label="Cai (same colour)" if raw else "Cai")])
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=7, frameon=False,
               title="plate cases" if kind == "plate" else "free twins (no plate)", title_fontsize=8)
    return _save(fig, out)


#: Distance ticks on the ray figures [m]: plain numbers, no minor labels (a ray
#: cut at the plate spans less than a decade, where log minor labels collide).
RAY_TICKS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _ray_axis(ax) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(RAY_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


#: ray-profiles rows: key, label, log axis.
RAY_ROWS = (("n", "n [m$^{-3}$]", True), ("U_r", "$U_r$ [m/s]", False),
            ("U_theta", r"$U_\theta$ [m/s]", False), ("U_perp", r"$U_\perp$ [m/s]", False),
            ("alpha", r"$\alpha$ [deg]", False), ("T", "$T_{tr}$ [K]", False))


def ray_profiles(free: pd.DataFrame, plate: pd.DataFrame, geom: dict, out: Path) -> Path:
    """Columns: the rays (θ from the nozzle axis); rows n, U_r, U_θ, U_⊥, α, T
    against distance R from the exit centre (log), one y scale per row so the
    rays compare directly. Free twin, plate case, Cai;
    solid y-plane (z = 0), dashed z-plane (y = 0). Grey verticals: the spheres;
    black bar at the end: the ray meets the plate face."""
    from plumetools.plateugf.spherefields import ray_end
    thetas = sorted(plate["theta"].unique())
    fig, axes = plt.subplots(len(RAY_ROWS), len(thetas), figsize=(2.3 * len(thetas), 1.6 * len(RAY_ROWS)),
                             sharex="col", sharey="row", squeeze=False, constrained_layout=True)
    for c, theta in enumerate(thetas):
        for plane, ls in (("y", "-"), ("z", "--")):
            for df, colour, cai in ((free, FREE, False), (plate, PLATE, False), (free, CAI, True)):
                d = df[(df["theta"] == theta) & (df["plane"] == plane)]
                for r, (key, _, _) in enumerate(RAY_ROWS):
                    column = f"{key}_cai" if cai else key
                    if column in d:
                        axes[r, c].plot(d["R"], d[column], color=colour, ls=ls,
                                        lw=0.9 if cai else 1.1)
            end = ray_end(theta, plane, geom.get("plate"), np.inf)
            if np.isfinite(end):
                for r in range(len(RAY_ROWS)):
                    axes[r, c].axvline(end, color="k", lw=1.6 if plane == "y" else 0.8, ls=ls, alpha=0.7)
        for r, (key, label, log) in enumerate(RAY_ROWS):
            ax = axes[r, c]
            _ray_axis(ax)
            if log:
                ax.set_yscale("log")
            for R in geom.get("radii", []):
                ax.axvline(R, color="0.75", lw=0.6, zorder=0)
            if c == 0:
                ax.set_ylabel(label)
        axes[0, c].set_title(rf"$\theta = {theta:g}^\circ$", fontsize=9)
        axes[-1, c].set_xlabel("R [m]")
    handles = [Line2D([], [], color=FREE, label=SOURCE_LABEL["free"]),
               Line2D([], [], color=PLATE, label=SOURCE_LABEL["plate"]),
               Line2D([], [], color=CAI, label="Cai"),
               Line2D([], [], color="0.4", ls="-", label="y-plane (z = 0)"),
               Line2D([], [], color="0.4", ls="--", label="z-plane (y = 0)"),
               Line2D([], [], color="0.75", label="spheres"),
               Line2D([], [], color="k", lw=1.6, label="plate face")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=7, frameon=False)
    return _save(fig, out)


#: sphere-family rows in units: the ray rows and the outward mass flux per steradian.
SPHERE_RAW_ROWS = None   # set below RAW_ROWS

#: ray-family rows in units: key, label, log axis, reference (None: Cai per Kn).
RAW_ROWS = (("n", r"$n$ [m$^{-3}$]", True, None),
            ("U_r", r"$U_r$ [m/s]", False, None),
            ("U_perp", r"$U_\perp$ [m/s]", False, None),
            ("alpha", r"$\alpha$ [deg]", False, None),
            ("T", r"$T_{tr}$ [K]", True, None))
SPHERE_RAW_ROWS = RAW_ROWS + (("flux", r"$d\dot m_\mathrm{out}/d\Omega$ [kg s$^{-1}$ sr$^{-1}$]", True, None),)


def ray_family(cases: dict, out: Path, kind: str = "plate", raw: bool = False) -> Path | None:
    """The ray profiles of every Kn case on one figure: columns the rays, rows n,
    U_r, U_⊥ over Cai's, α − α_Cai, T over Cai's, against R (log), one y scale
    per row; y-plane; one
    colour per Kn, one ``kind`` per figure ("plate" or "free"); dotted = Cai.
    ``raw``: the values in their units (n, U_r, U_⊥, α, T), each Kn's Cai profile
    dotted in its colour. None (nothing written)
    when no case has ray profiles."""
    have = {n: c for n, c in cases.items() if c.get("rays") is not None}
    if not have:
        return None
    rows = RAW_ROWS if raw else [r for r in FAMILY_ROWS if r[0] != "flux"]
    thetas = sorted({float(t) for c in have.values() for t in c["rays"]["theta"].unique()})
    kns = np.log10([c["kn"] for c in have.values()])
    span = (kns.max() - kns.min()) or 1.0
    colours = {n: plt.cm.viridis(0.85 * (math.log10(c["kn"]) - kns.min()) / span) for n, c in have.items()}
    fig, axes = plt.subplots(len(rows), len(thetas), figsize=(2.3 * len(thetas), 1.75 * len(rows)),
                             sharex="col", sharey="row", squeeze=False, constrained_layout=True)
    for name, c in have.items():
        rays = c["rays"]
        for j, theta in enumerate(thetas):
            for ls in ("-",):
                d = rays[(rays["case"] == kind) & (rays["theta"] == theta) & (rays["plane"] == "y")]
                for i, (key, _, _, _) in enumerate(rows):
                    if key not in d or f"{key}_cai" not in d:
                        continue
                    if raw:
                        axes[i, j].plot(d["R"], d[key], color=colours[name], ls="-", lw=1.1)
                        axes[i, j].plot(d["R"], d[f"{key}_cai"], color=colours[name], ls=":", lw=1.0)
                        continue
                    with np.errstate(divide="ignore", invalid="ignore"):
                        y = (d[key] - d[f"{key}_cai"]) if key == "alpha" else d[key] / d[f"{key}_cai"]
                    axes[i, j].plot(d["R"], np.where(np.isfinite(y), y, np.nan), color=colours[name],
                                    ls=ls, lw=1.1)
    for j, theta in enumerate(thetas):
        axes[0, j].set_title(rf"$\theta = {theta:g}^\circ$ (y-plane)", fontsize=9)
        axes[-1, j].set_xlabel("R [m]")
        for i, (_, label, log, ref) in enumerate(rows):
            _ray_axis(axes[i, j])
            if ref is not None:
                axes[i, j].axhline(ref, color=CAI, lw=0.7, ls=":")
            if log:
                axes[i, j].set_yscale("log")
            if j == 0:
                axes[i, j].set_ylabel(label, fontsize=8)
    handles = ([Line2D([], [], color=colours[n], label=n.replace("Kn", "Kn = ").replace("p", "."))
                for n in have]
               + [Line2D([], [], color=CAI, ls=":", label="Cai (same colour)" if raw else "Cai")])
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=7, frameon=False,
               title="plate cases" if kind == "plate" else "free twins (no plate)", title_fontsize=8)
    return _save(fig, out)


#: Plate loads followed in time (``diagnostics.LOADS`` order): label, Cai's value
#: in summary.json as a key path (None: no Cai reference for that load).
LOAD_ROWS = {
    "Fx": (r"$F_x$ [N]", None),
    "ShearAbsUp": (r"$\int|\tau|\,dA$, upstream [N]", ("shear", "shear_abs_cai")),
    "Q": (r"$Q$ [W]", ("heat_budget", "Q_cai")),
    "MHalfY": (r"$M_{\rm half,y}$ [N m]", ("spanwise", "y", "M_half_cai")),
}
CONV_FLOOR = 1e-6


def _num(v) -> float:
    return float(v) if v is not None and _finite(float(v)) else math.nan


def _dig(d: dict, path) -> float:
    for key in path or ():
        if not isinstance(d, dict) or key not in d:
            return math.nan
        d = d[key]
    return _num(d) if path else math.nan


def loads_vs_time(binned: pd.DataFrame, summary: dict, out: Path) -> Path:
    """Each plate load against time (left: block means, running mean from the
    settling time, steady mean ± 2 SEM, Cai) and its convergence (right:
    |running / steady − 1| against 2 SEM / |mean|)."""
    window = summary.get("window", {})
    t_start = _num(window.get("average_start_plate"))
    transit = _num(window.get("t_transit"))
    fig, axes = plt.subplots(len(LOAD_ROWS), 2, figsize=(10.0, 2.3 * len(LOAD_ROWS)), sharex=True,
                             squeeze=False)
    for i, (load, (label, cai_path)) in enumerate(LOAD_ROWS.items()):
        ax, cx = axes[i]
        d = binned[binned["load"] == load].sort_values("t_end")
        s = summary.get("loads", {}).get(load, {})
        mean, sem, settle, conv = (_num(s.get(k)) for k in ("mean", "sem", "settle_t", "converged_t"))
        t = d["t_end"].to_numpy(float)
        if _finite(t_start) and t_start > 0:
            for a in (ax, cx):
                a.axvspan(0.0, t_start, facecolor="0.9", edgecolor="0.75", lw=0.5,
                          label="startup leg" if a is ax else None)
        ax.plot(t, d["mean"], color=PLATE, lw=0.6, alpha=0.6, label="block mean")
        ax.plot(t, d["running_mean"], color=PLATE, lw=1.8, label="running mean (from settling)")
        if _finite(settle):
            for a in (ax, cx):
                a.axvline(settle, color="0.3", ls=":", lw=1.0, label="settling time" if a is ax else None)
        if _finite(mean) and _finite(sem):
            ax.fill_between([settle if _finite(settle) else t[0], t[-1]], mean - 2 * sem, mean + 2 * sem,
                            color=PLATE, alpha=0.25, lw=0, label=r"steady mean $\pm 2$ SEM")
        cai = _dig(summary, cai_path)
        if _finite(cai):
            ax.axhline(cai, color=CAI, ls="--", lw=1.0, label="Cai (collisionless)")
        ax.set_ylabel(label)
        flags = s.get("flags") or []
        if flags:
            ax.text(0.99, 0.04, ", ".join(flags), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7, color="#B00000")
        if _finite(mean) and mean != 0:
            rel = np.clip(np.abs(d["running_mean"].to_numpy(float) / mean - 1.0), CONV_FLOOR, None)
            cx.plot(t, rel, color=PLATE, lw=1.4, label=r"$|\bar F(t)/\bar F_\infty - 1|$")
            if _finite(sem):
                cx.axhline(2 * sem / abs(mean), color="0.3", ls="--", lw=1.0, label=r"$2\,$SEM$/|\bar F_\infty|$")
        cx.set_yscale("log")
        if _finite(conv):
            cx.axvline(conv, color="#009E73", lw=1.2, label="converged")
            cx.text(conv, 0.96, f" {conv:.4g} s", transform=cx.get_xaxis_transform(), color="#009E73",
                    fontsize=7, ha="left", va="top")
        cx.set_ylabel("relative change")
    for col, loc in ((0, "best"), (1, "lower left")):
        seen = {}
        for a in axes[:, col]:
            for h, lab in zip(*a.get_legend_handles_labels()):
                seen.setdefault(lab, h)
        axes[0][col].legend(seen.values(), seen.keys(), fontsize=7, loc=loc)
    for a in axes[-1]:
        a.set_xlabel(r"$t$ [s]")
    if _finite(transit) and transit > 0:
        for a in axes[0]:
            top = a.secondary_xaxis("top", functions=(lambda x: x / transit, lambda x: x * transit))
            top.set_label("transits")
            top.set_xlabel(r"$t/t_{\rm transit}$")
    fig.suptitle("Plate loads vs time (plate run): steady state and convergence")
    fig.tight_layout()
    return _save(fig, out)


def loads_time_family(cases: dict, out: Path) -> Path | None:
    """Each plate load of every Kn case over its steady mean against t/t_transit
    (block means thin, running means thick, settling time as a dot); None when
    there is no case."""
    if not cases:
        return None
    from plumetools.cai2012ugf.familyplots import KN_LABEL, kn_colour, kn_text
    fig, axes = plt.subplots(len(LOAD_ROWS), 1, figsize=(7.5, 2.2 * len(LOAD_ROWS)), sharex=True,
                             squeeze=False)
    for ax, (load, (label, _)) in zip(axes[:, 0], LOAD_ROWS.items()):
        for name, c in cases.items():
            s = c["summary"]["loads"].get(load, {})
            mean, settle = _num(s.get("mean")), _num(s.get("settle_t"))
            if not _finite(mean) or mean == 0:
                continue
            transit = float(c["summary"]["window"]["t_transit"])
            d = c["binned"][c["binned"]["load"] == load].sort_values("t_end")
            x = d["t_end"].to_numpy(float) / transit
            colour = kn_colour(c["kn"])
            ax.plot(x, d["mean"] / mean, color=colour, lw=0.6, alpha=0.55)
            ax.plot(x, d["running_mean"] / mean, color=colour, lw=1.8, label=kn_text(c["kn"]))
            if _finite(settle):
                ax.plot([settle / transit], [1.0], "o", color=colour, ms=5, mec="k", mew=0.5)
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_ylabel(f"{label.split(' [')[0]} / steady")
    axes[-1, 0].set_xlabel(r"$t/t_{\rm transit}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color="0.4", lw=0.6, label="block mean"),
                Line2D([], [], color="0.4", lw=1.8, label="running mean (from settling)"),
                Line2D([], [], color="0.4", marker="o", ls="", mec="k", label="settling time")]
    axes[0, 0].legend(handles=handles, fontsize=7, loc="lower right", title=KN_LABEL, title_fontsize=7)
    fig.suptitle("Plate loads over their steady means: how many transits to settle")
    fig.tight_layout()
    return _save(fig, out)
