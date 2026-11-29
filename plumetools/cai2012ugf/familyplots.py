"""Figures of the cai2012-unigas family comparison with Cai's solution.

Drawn from the tables of :func:`plumetools.cai2012ugf.family.family_tables`;
labels are symbols only (meanings in the run's ``metadata.yaml``). Every
figure is written as PNG (300 dpi) and PDF:

    profiles_<line>   simulation (solid) and Cai (dashed) vs distance, per Kn_e
    error_<line>      signed relative error vs distance, per Kn_e
    total_<q>         RMS relative error vs Kn_e, one curve per line + plane
    rms_disagreement_vs_kn
                       area-weighted plane RMS relative error (%) vs Kn_e
    field_error       signed relative error on the meridional plane
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plumetools.cai2012ugf.family import LINES, QUANTITIES, snap_coordinates  # noqa: E402

STYLE = {
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight",
}
VALUE_LABEL = {"n": r"$n/n_0$", "u": r"$u\sqrt{\beta_0}$", "T": r"$T/T_0$", "p": r"$p/p_0$"}
ERROR_LABEL = {q: rf"$\varepsilon_{q}$" for q in QUANTITIES}
QUANTITY_TITLE = {"n": "Density", "u": "Velocity", "T": "Temperature", "p": "Pressure"}
FIELD_ROW_LABEL = {"n": "Number density", "u": "Radial velocity",
                   "T": "Temperature", "p": "Pressure"}
RMS_LABEL = {q: rf"$\langle \varepsilon_{q}^2 \rangle^{{1/2}}$" for q in QUANTITIES}
KN_LABEL = r"$\mathrm{Kn}_e$"
LOG_KN_RANGE = (-4.0, 2.0)          # fixed: a Kn_e keeps its colour as cases are added
CMAP_KN = matplotlib.colormaps["viridis"]
CMAP_ERROR = matplotlib.colormaps["RdBu_r"]
REGION_STYLE = {                    # region -> (label, marker, colour)
    "centreline": ("centreline", "o", "k"),
    "theta05": (r"$5^\circ$", "s", "C0"), "theta10": (r"$10^\circ$", "^", "C1"),
    "theta20": (r"$20^\circ$", "v", "C2"), "theta40": (r"$40^\circ$", "D", "C3"),
    "theta80": (r"$80^\circ$", "P", "C4"), "plane": ("plane", "*", "C7"),
}
TOTAL_SUMMARY_STYLE = {
    "n": ("Number density", "#0072B2", "o"),
    "u": ("Radial velocity", "#E69F00", "s"),
    "T": ("Temperature", "#009E73", "^"),
    "p": ("Pressure", "#D55E00", "D"),
}


def kn_colour(kn: float) -> tuple:
    """The Kn_e colour, identical in every figure (viridis over log10 Kn_e in
    [-4, 2], clipped)."""
    lo, hi = LOG_KN_RANGE
    return tuple(CMAP_KN(min(1.0, max(0.0, (math.log10(kn) - lo) / (hi - lo)))))


def kn_text(kn: float) -> str:
    exponent = math.log10(kn)
    if abs(exponent - round(exponent)) < 1e-9:
        return rf"$10^{{{int(round(exponent))}}}$"
    return rf"${kn:g}$"


def _field_kn_title(kn: float) -> str:
    exponent = math.log10(kn)
    if abs(exponent - round(exponent)) < 1e-9:
        value = rf"\mathbf{{10}}^{{\mathbf{{{int(round(exponent))}}}}}"
    else:
        value = rf"\mathbf{{{kn:g}}}"
    return rf"$\mathbf{{Kn}}_{{\mathbf{{e}}}} = {value}$"


def line_tag(line: str) -> str:
    theta = LINES[line]
    return "centreline" if theta is None else rf"$\theta = {theta:g}^\circ$"


def _distance_label(line: str) -> str:
    return r"$x/D$" if LINES[line] is None else r"$R/D$"


def _save(fig, out_dir: Path, stem: str) -> list[Path]:
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def _kns(table: pd.DataFrame) -> list[float]:
    return sorted(table["kn"].unique(), reverse=True) if len(table) else []


def _kn_legend(fig, kns, extra=()):
    """One legend for the whole figure, outside the panels (never over data)."""
    handles = [Line2D([], [], color=kn_colour(k), label=kn_text(k)) for k in kns]
    fig.legend(handles=[*handles, *extra], title=KN_LABEL, loc="outside right center")


def _grid_axes():
    return plt.subplots(2, 2, figsize=(6.5, 5.0), constrained_layout=True)


def _panel_title(ax, title: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=5)


def profile_curves(data: pd.DataFrame, q: str) -> list[tuple[float, str, np.ndarray, np.ndarray]]:
    """(Kn_e, "sim" | "cai", s, value) per case for one quantity on one line:
    every case's own (bin-matched) Cai, since the sampling differs per mesh."""
    out = []
    for kn in _kns(data):
        d = data[(data["kn"] == kn) & (data["quantity"] == q) & data["valid"]]
        s = d["s"].to_numpy(float)
        out += [(kn, "sim", s, d["sim"].to_numpy(float)),
                (kn, "cai", s, d["cai"].to_numpy(float))]
    return out


def _profiles(lines: pd.DataFrame, line: str, out_dir: Path) -> list[Path]:
    data = lines[lines["line"] == line]
    fig, axes = _grid_axes()
    for ax, q in zip(axes.flat, QUANTITIES):
        for kn, kind, s, y in profile_curves(data, q):
            if kind == "sim":
                ax.plot(s, y, "-", color=kn_colour(kn))
            else:
                ax.plot(s, y, "--", color=kn_colour(kn), lw=0.8)
        if q == "n" and (data.query("quantity == 'n' and valid")[["sim", "cai"]] > 0).any().any():
            ax.set_yscale("log")
        ax.set_xlabel(_distance_label(line))
        ax.set_ylabel(VALUE_LABEL[q])
        _panel_title(ax, QUANTITY_TITLE[q])
    axes.flat[0].text(0.97, 0.95, line_tag(line), transform=axes.flat[0].transAxes,
                      ha="right", va="top")
    styles = (Line2D([], [], color="k", ls="-", label="USP–DSMC"),
              Line2D([], [], color="k", ls="--", label="Cai"))
    _kn_legend(fig, _kns(data), styles)
    return _save(fig, out_dir, f"profiles_{line}")


def nice_limit(value: float) -> float:
    """``value`` rounded up to the next 1, 2, 2.5, 5 x 10^k, so shared axis
    and colour limits land on round numbers."""
    if not np.isfinite(value) or value <= 0.0:
        return 1.0
    scale = 10.0 ** math.floor(math.log10(value))
    for step in (1.0, 2.0, 2.5, 5.0, 10.0):
        if value <= step * scale * (1.0 + 1e-9):
            return step * scale
    return 10.0 * scale


def error_line_limit(rel: np.ndarray) -> float:
    """One symmetric y-limit shared by every panel of an ``error_*`` figure:
    the 99th percentile |eps| over all quantities (outliers at the density
    floor would flatten the rest), rounded up."""
    finite = np.abs(np.asarray(rel, float))
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return 1.0
    return nice_limit(max(0.01, 1.05 * float(np.percentile(finite, 99))))


def _errors(lines: pd.DataFrame, line: str, out_dir: Path) -> list[Path]:
    data = lines[lines["line"] == line]
    limit = error_line_limit(data.loc[data["valid"].astype(bool), "rel"].to_numpy(float))
    fig, axes = _grid_axes()
    for ax, q in zip(axes.flat, QUANTITIES):
        sub = data[(data["quantity"] == q) & data["valid"]]
        for kn in _kns(data):
            d = sub[sub["kn"] == kn]
            ax.plot(d["s"], d["rel"], "-", color=kn_colour(kn))
        ax.axhline(0.0, color="0.5", lw=0.5)
        ax.set_ylim(-limit, limit)        # same scale in every panel
        ax.set_xlabel(_distance_label(line))
        ax.set_ylabel(ERROR_LABEL[q])
        _panel_title(ax, QUANTITY_TITLE[q])
    axes.flat[0].text(0.97, 0.95, line_tag(line), transform=axes.flat[0].transAxes,
                      ha="right", va="top")
    _kn_legend(fig, _kns(data))
    return _save(fig, out_dir, f"error_{line}")


MIN_TOTAL_POINTS = 5      # a total over fewer valid bins/cells is not plotted


def plottable_totals(totals: pd.DataFrame) -> pd.DataFrame:
    """Totals worth a point in ``total_*``: the area-weighted plane and the
    lines, with at least MIN_TOTAL_POINTS valid points and a positive RMS."""
    keep = ((totals["region"] != "plane") | (totals["weighting"] == "area"))
    keep &= totals["n_valid"] >= MIN_TOTAL_POINTS
    keep &= np.isfinite(totals["rms_rel"]) & (totals["rms_rel"] > 0)
    return totals[keep]


def _total(totals: pd.DataFrame, q: str, out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    data = plottable_totals(totals[totals["quantity"] == q])
    positive = False
    for region, (label, marker, colour) in REGION_STYLE.items():
        d = data[data["region"] == region].sort_values("kn")
        if len(d):
            positive = True
            ax.plot(d["kn"], d["rms_rel"], marker=marker, color=colour, label=label,
                    ls="-" if region != "plane" else ":")
    ax.set_xscale("log")
    if positive:
        ax.set_yscale("log")
    ax.set_xlabel(KN_LABEL)
    ax.set_ylabel(RMS_LABEL[q])
    _panel_title(ax, QUANTITY_TITLE[q])
    fig.legend(loc="outside right center")
    return _save(fig, out_dir, f"total_{q}")


def _total_summary(totals: pd.DataFrame, out_dir: Path) -> list[Path]:
    data = totals[(totals["region"] == "plane") & (totals["weighting"] == "area")]
    data = plottable_totals(data)
    fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
    for q in QUANTITIES:
        label, colour, marker = TOTAL_SUMMARY_STYLE[q]
        d = data[data["quantity"] == q].sort_values("kn", ascending=False)
        if len(d):
            ax.plot(d["kn"], 100.0 * d["rms_rel"], color=colour, marker=marker,
                    label=label)
    ax.set_xscale("log")
    kns = data["kn"].unique()
    if len(kns) > 1:
        ax.set_xlim(float(kns.max()), float(kns.min()))
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Exit Knudsen number")
    ax.set_ylabel("Area-weighted RMS relative disagreement (%)")
    _panel_title(ax, "RMS Relative Disagreement")
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="0.85", lw=0.5)
    if ax.lines:
        ax.legend(loc="upper left")
    return _save(fig, out_dir, "rms_disagreement_vs_kn")


def _edges(centres: np.ndarray) -> np.ndarray:
    c = np.sort(np.unique(centres))
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def plane_grid(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One case's plane error on its (rectilinear) grid: distinct x and z
    centres after merging round-off jitter, and ``grid[z, x]`` = the mean
    valid ``rel`` of the cells there (the cells either side of the plane share
    a position); NaN where no valid cell."""
    x = snap_coordinates(d["x"].to_numpy(float))
    z = snap_coordinates(d["z"].to_numpy(float))
    rel = np.where(d["valid"].to_numpy(bool), d["rel"].to_numpy(float), np.nan)
    cells = pd.DataFrame({"x": x, "z": z, "rel": rel}).groupby(["z", "x"])["rel"].mean()
    xs, zs = np.sort(np.unique(x)), np.sort(np.unique(z))
    grid = np.full((zs.size, xs.size), np.nan)
    zi = np.searchsorted(zs, cells.index.get_level_values("z"))
    xi = np.searchsorted(xs, cells.index.get_level_values("x"))
    grid[zi, xi] = cells.to_numpy()
    return xs, zs, grid


def field_limits(plane: pd.DataFrame) -> dict:
    """Per quantity: the field map's symmetric colour limit and the fraction
    of valid cells beyond it (drawn saturated). The limit is the same for
    every quantity, so all rows share one colour scale: the largest per-
    quantity min(1, 98th percentile |eps|) over valid cells of all cases,
    rounded up."""
    values_by_q, own = {}, []
    for q in QUANTITIES:
        sub = plane[(plane["quantity"] == q) & plane["valid"]] if len(plane) else plane
        values = np.abs(sub["rel"].to_numpy(float)) if len(sub) else np.array([])
        values_by_q[q] = values = values[np.isfinite(values)]
        if values.size:
            own.append(max(1e-3, min(1.0, float(np.percentile(values, 98)))))
    limit = min(1.0, nice_limit(max(own))) if own else 1.0
    out = {}
    for q in QUANTITIES:
        values = values_by_q[q]
        out[q] = {"limit": round(limit, 6),
                  "saturated_fraction": round(float((values > limit).mean()), 6)
                  if values.size else 0.0}
    return out


def _field(plane: pd.DataFrame, out_dir: Path) -> list[Path]:
    kns = _kns(plane)
    ncol = max(1, len(kns))
    fig, axes = plt.subplots(len(QUANTITIES), ncol, figsize=(1.7 * ncol + 0.9, 6.8),
                             squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    limits = field_limits(plane)
    for row, q in enumerate(QUANTITIES):
        limit = limits[q]["limit"]
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
        mesh = None
        for col, kn in enumerate(kns):
            ax = axes[row, col]
            d = plane[(plane["kn"] == kn) & (plane["quantity"] == q)]
            xs, zs, grid = plane_grid(d)
            mesh = ax.pcolormesh(_edges(xs), _edges(zs), np.ma.masked_invalid(grid),
                                 cmap=CMAP_ERROR, norm=norm, shading="flat")
            ax.set_aspect("equal")
            ax.set_facecolor("0.8")          # excluded / no data: grey, not "zero error" white
            if row == 0:
                ax.set_title(_field_kn_title(kn), fontsize=11, fontweight="bold")
            if row == len(QUANTITIES) - 1:
                ax.set_xlabel(r"$x/D$")
            if col == 0:
                ax.set_ylabel(FIELD_ROW_LABEL[q], fontsize=11, fontweight="bold")
        if mesh is not None:
            fig.colorbar(mesh, ax=axes[row, :].tolist(), shrink=0.9, extend="both")
    fig.supylabel(r"$z/D$")
    return _save(fig, out_dir, "field_error")


def draw_all(lines: pd.DataFrame, totals: pd.DataFrame, plane: pd.DataFrame,
             out_dir: Path) -> list[Path]:
    """Every figure of the family comparison into ``out_dir``; the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with plt.rc_context(STYLE):
        for line in LINES:
            paths += _profiles(lines, line, out_dir)
            paths += _errors(lines, line, out_dir)
        for q in QUANTITIES:
            paths += _total(totals, q, out_dir)
        paths += _total_summary(totals, out_dir)
        paths += _field(plane, out_dir)
    return paths
