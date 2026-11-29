"""Figures of the plate-unigas family comparison with Cai's impingement model.

Drawn from the tables of :mod:`plumetools.plateugf.family`; labels are symbols
only (meanings in the run's ``metadata.yaml``). Every figure is PNG (300 dpi)
and PDF. Two sets of line figures plus five family figures:

    zD<h>_profiles_along_y|z   per stand-off, coloured by Kn_e: sim (solid), Cai (dashed)
    zD<h>_error_along_y|z      per stand-off, coloured by Kn_e: signed relative error
    zD<h>_face_error           per stand-off: relative error on the plate quarter, rows Kn_e
    Kn<k>_profiles_along_y|z   per Kn_e, coloured by stand-off
    Kn<k>_error_along_y|z      per Kn_e, coloured by stand-off
    total_error_lines          RMS relative error vs Kn_e per line, one curve per stand-off
    total_error_face           area-weighted RMS relative error over the face vs Kn_e
    integrated_ratio           Fx, Q, int|tau| sim/Cai vs Kn_e (whole plate solid, upstream dashed)
    integrated_error_vs_standoff
                               signed integrated-load difference from Cai vs stand-off
    moments                    pivot moments sim/Cai and half-plate centres of pressure vs Kn_e

Cases post-processed in a leg other than ``sampling`` are drawn with hollow markers.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plumetools.cai2012ugf.familyplots import (KN_LABEL, STYLE, _save, kn_colour, nice_limit,  # noqa: E402
                                              kn_text)
from plumetools.plateugf.family import LINES, QUANTITIES  # noqa: E402

plt.rcParams.update(STYLE)

# Okabe-Ito: colour-blind safe, and none of them on the viridis Kn_e scale.
STANDOFF_STYLE = {25: ("#0072B2", "o"), 50: ("#009E73", "s"), 100: ("#D55E00", "^")}
_UNKNOWN_STANDOFF = ("#7f7f7f", "D")
VALUE_LABEL = {"p": r"$p/p_{C,0}$", "tau": r"$\tau/\tau_{C,\max}$", "q": r"$q/q_{C,0}$"}
ERROR_LABEL = {"p": r"$\varepsilon_p$", "tau": r"$\varepsilon_\tau$", "q": r"$\varepsilon_q$"}
QUANTITY_TITLE = {"p": "Pressure", "tau": "Shear Stress", "q": "Heat Flux"}
RMS_LABEL = {q: rf"$\langle {ERROR_LABEL[q][1:-1]}^2\rangle^{{1/2}}$" for q in QUANTITIES}
COORD_LABEL = {"along_y": r"$y/H$", "along_z": r"$z/H$"}
LINE_TAG = {"along_y": r"$z = 0$", "along_z": r"$y = 0$"}
ZD_LABEL = r"$z/D$"
MIN_TOTAL_POINTS = 5


def standoff_style(zd: float) -> tuple[str, str]:
    return STANDOFF_STYLE.get(int(round(zd)), _UNKNOWN_STANDOFF)


def kn_tag(kn: float) -> str:
    """The case-name form of Kn_e: 0.01 -> 'Kn0p01'."""
    return "Kn" + f"{kn:g}".replace(".", "p")


def _hollow(leg: str, colour) -> dict:
    return {"markerfacecolor": "none" if leg != "sampling" else colour}


def _row_axes(n: int = 3):
    return plt.subplots(1, n, figsize=(7.2, 2.5), constrained_layout=True)


def _tag(ax, text: str) -> None:
    ax.text(0.97, 0.95, text, transform=ax.transAxes, ha="right", va="top")


def _panel_title(ax, title: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=5)


def _kind_handles() -> tuple:
    return (Line2D([], [], color="k", ls="-", marker="o", ms=3, label="USP–DSMC"),
            Line2D([], [], color="k", ls="--", label="Cai"))


def _legend(fig, entries, title: str, extra=()) -> None:
    handles = [Line2D([], [], color=c, marker=m, label=lab) for lab, c, m in entries]
    fig.legend(handles=[*handles, *extra], title=title, loc="outside right center")


def error_limit(values: np.ndarray) -> float:
    """Symmetric y-limit of an error panel: the largest finite |error|, so no
    curve is ever cut off (the low-Kn_e errors are the point of the figure)."""
    return nice_limit(_symmetric_limit(np.asarray(values, float), 100))


def _symmetric_limit(values: np.ndarray, pct: float) -> float:
    finite = np.abs(values[np.isfinite(values)])
    return max(0.01, 1.05 * float(np.percentile(finite, pct))) if finite.size else 1.0


# --------------------------------------------------------------------------- #
# line figures: one routine draws both sets
# --------------------------------------------------------------------------- #

def _series(data: pd.DataFrame, by: str):
    """(key, colour, marker, leg, rows) per series of a line figure."""
    keys = sorted(data[by].unique(), reverse=(by == "kn"))
    for key in keys:
        d = data[data[by] == key]
        if by == "kn":
            colour, marker = kn_colour(key), "o"
        else:
            colour, marker = standoff_style(key)
        yield key, colour, marker, d["leg"].iloc[0], d


def _line_figure(data: pd.DataFrame, line: str, by: str, kind: str, title: str,
                 out_dir: Path, stem: str) -> list[Path]:
    fig, axes = _row_axes()
    shared = error_limit(np.concatenate([data[f"{q}_rel"].to_numpy(float)
                                         for q in QUANTITIES])) if kind == "errors" else None
    for ax, q in zip(axes, QUANTITIES):
        for _, colour, marker, leg, d in _series(data, by):
            s = d["s_over_H"]
            if kind == "profiles":
                ax.plot(s, d[f"{q}_sim"], "-", color=colour, marker=marker, ms=2.5,
                        **_hollow(leg, colour))
                ax.plot(s, d[f"{q}_cai"], "--", color=colour, lw=0.8)
            else:
                ax.plot(s, d[f"{q}_rel"], "-", color=colour, marker=marker, ms=2.5,
                        **_hollow(leg, colour))
        if kind == "errors":
            ax.axhline(0.0, color="0.5", lw=0.5)
            ax.set_ylim(-shared, shared)         # same scale in every panel
            ax.set_ylabel(ERROR_LABEL[q])
        else:
            ax.set_ylabel(VALUE_LABEL[q])
        _panel_title(ax, QUANTITY_TITLE[q])
        ax.set_xlabel(COORD_LABEL[line])
    _tag(axes[0], f"{title}, {LINE_TAG[line]}")
    entries = [((kn_text(k) if by == "kn" else f"{k:g}"), c, m)
               for k, c, m, _, _ in _series(data, by)]
    _legend(fig, entries, KN_LABEL if by == "kn" else ZD_LABEL,
            _kind_handles() if kind == "profiles" else ())
    return _save(fig, out_dir, stem)


def _face_error(faces: pd.DataFrame, zd: float, out_dir: Path) -> list[Path]:
    data = faces[faces["zd"] == zd]
    kns = sorted(data["kn"].unique(), reverse=True)
    fig, axes = plt.subplots(len(kns), 3, figsize=(7.2, 1.6 + 1.5 * len(kns)),
                             constrained_layout=True, squeeze=False)
    lim = nice_limit(_symmetric_limit(np.concatenate(
        [data[f"{q}_rel"].to_numpy(float) for q in QUANTITIES]), 98))  # one scale, all columns
    for j, q in enumerate(QUANTITIES):
        image = None
        for i, kn in enumerate(kns):
            ax, d = axes[i, j], data[data["kn"] == kn]
            _panel_title(ax, QUANTITY_TITLE[q])
            floored = d[f"{q}_rel"].isna()
            ax.scatter(d["y_over_H"][floored], d["z_over_H"][floored], c="0.8", s=2,
                       marker="s", lw=0, rasterized=True)
            image = ax.scatter(d["y_over_H"][~floored], d["z_over_H"][~floored],
                               c=d[f"{q}_rel"][~floored], cmap="RdBu_r", vmin=-lim, vmax=lim,
                               s=2, marker="s", lw=0, rasterized=True)
            ax.set_aspect("equal")
            if i == len(kns) - 1:
                ax.set_xlabel(r"$y/H$")
            if j == 0:
                ax.set_ylabel(r"$z/H$")
                _tag(ax, rf"$\mathrm{{Kn}}_e = ${kn_text(kn)}")
        if image is not None:
            fig.colorbar(image, ax=axes[:, j], location="top", extend="both",
                         label=ERROR_LABEL[q], shrink=0.8)
    return _save(fig, out_dir, f"zD{zd:g}_face_error")


# --------------------------------------------------------------------------- #
# family figures: values vs Kn_e, one curve per stand-off
# --------------------------------------------------------------------------- #

def _vs_kn(ax, d: pd.DataFrame, y: str, colour, marker, ls="-") -> None:
    d = d.sort_values("kn")
    ax.plot(d["kn"], d[y], ls=ls, color=colour, lw=0.8)
    for leg, part in d.groupby("leg"):
        ax.plot(part["kn"], part[y], ls="none", marker=marker, color=colour,
                **_hollow(leg, colour))


def _zd_entries(table: pd.DataFrame):
    return [(f"{z:g}", *standoff_style(z)) for z in sorted(table["zd"].unique())]


def _total_lines(totals: pd.DataFrame, out_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), constrained_layout=True, sharex=True)
    data = totals[(totals["n_rel"] >= MIN_TOTAL_POINTS) & (totals["rms_rel"] > 0)]
    for i, line in enumerate(LINES):
        for j, q in enumerate(QUANTITIES):
            ax = axes[i, j]
            sub = data[(data["region"] == line) & (data["quantity"] == q)]
            for zd, d in sub.groupby("zd"):
                _vs_kn(ax, d, "rms_rel", *standoff_style(zd))
            ax.set_xscale("log")
            if len(sub):
                ax.set_yscale("log")
            ax.set_ylabel(RMS_LABEL[q])
            _panel_title(ax, QUANTITY_TITLE[q])
            if i == 1:
                ax.set_xlabel(KN_LABEL)
            if j == 0:
                _tag(ax, LINE_TAG[line])
    _legend(fig, _zd_entries(totals), ZD_LABEL)
    return _save(fig, out_dir, "total_error_lines")


def _total_face(totals: pd.DataFrame, out_dir: Path) -> list[Path]:
    fig, axes = _row_axes()
    data = totals[(totals["region"] == "face") & (totals["n_rel"] >= MIN_TOTAL_POINTS)
                  & (totals["rms_rel"] > 0)]
    for ax, q in zip(axes, QUANTITIES):
        sub = data[data["quantity"] == q]
        for zd, d in sub.groupby("zd"):
            _vs_kn(ax, d, "rms_rel", *standoff_style(zd))
        ax.set_xscale("log")
        if len(sub):
            ax.set_yscale("log")
        ax.set_xlabel(KN_LABEL)
        ax.set_ylabel(RMS_LABEL[q])
        _panel_title(ax, QUANTITY_TITLE[q])
    _legend(fig, _zd_entries(totals), ZD_LABEL)
    return _save(fig, out_dir, "total_error_face")


INTEGRATED_LABEL = {"Fx_N": r"$F_x/F_{x,C}$", "Q_W": r"$Q/Q_C$",
                    "tau_int_N": r"$\int|\tau|\,dA \,/\, \int|\tau_C|\,dA$"}
INTEGRATED_ERROR_LABEL = {
    "Fx_N": r"$100\,(F_x/F_{x,C}-1)\,[\%]$",
    "Q_W": r"$100\,(Q/Q_C-1)\,[\%]$",
    "tau_int_N": r"$100\,(\int|\tau|\,dA/\int|\tau_C|\,dA-1)\,[\%]$",
}
INTEGRATED_ERROR_TITLE = {
    "Fx_N": "Normal Force",
    "Q_W": "Heat Transfer",
    "tau_int_N": "Shear Magnitude",
}


def _integrated(integrated: pd.DataFrame, out_dir: Path) -> list[Path]:
    fig, axes = _row_axes()
    shown = integrated[integrated["quantity"].isin(list(INTEGRATED_LABEL))]
    half = error_limit(shown["ratio"].to_numpy(float) - 1.0)  # one range about 1, every panel
    for ax, q in zip(axes, INTEGRATED_LABEL):
        for (zd, scope), d in integrated[integrated["quantity"] == q].groupby(["zd", "scope"]):
            _vs_kn(ax, d, "ratio", *standoff_style(zd), ls="-" if scope == "whole" else "--")
        ax.axhline(1.0, color="0.5", lw=0.5)
        ax.set_ylim(1.0 - half, 1.0 + half)
        ax.set_xscale("log")
        ax.set_xlabel(KN_LABEL)
        ax.set_ylabel(INTEGRATED_LABEL[q])
        _panel_title(ax, INTEGRATED_ERROR_TITLE[q])
    scopes = (Line2D([], [], color="k", ls="-", label="whole plate"),
              Line2D([], [], color="k", ls="--", label="upstream face"))
    _legend(fig, _zd_entries(integrated), ZD_LABEL, scopes)
    return _save(fig, out_dir, "integrated_ratio")


def _integrated_error_vs_standoff(integrated: pd.DataFrame, out_dir: Path,
                                  limit: float | None = None,
                                  stem: str = "integrated_error_vs_standoff") -> list[Path]:
    """Integrated-load error [%] vs stand-off; ``limit`` fixes the symmetric
    y-limit (default: the shared, rounded data limit)."""
    data = integrated[(integrated["scope"] == "whole")
                      & (integrated["leg"] == "sampling")].copy()
    data = data[np.isfinite(data["ratio"].to_numpy(float))]
    data["error_pct"] = 100.0 * (data["ratio"] - 1.0)
    kns = sorted(data["kn"].unique())
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "d", "h", "*")
    styles = {kn: (kn_colour(kn), markers[i % len(markers)])
              for i, kn in enumerate(kns)}

    fig, axes = _row_axes()
    lim = limit if limit is not None else error_limit(
        data.loc[data["quantity"].isin(list(INTEGRATED_LABEL)),
                 "error_pct"].to_numpy(float))                # same scale in every panel
    for ax, q in zip(axes, INTEGRATED_LABEL):
        quantity = data[data["quantity"] == q]
        for kn in kns:
            d = quantity[quantity["kn"] == kn].sort_values("zd")
            colour, marker = styles[kn]
            ax.plot(d["zd"], d["error_pct"], "-", color=colour, marker=marker,
                    ms=2.5)
        ax.axhline(0.0, color="0.5", lw=0.5)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(r"$z_d = H/D_e$")
        ax.set_ylabel(INTEGRATED_ERROR_LABEL[q])
        _panel_title(ax, INTEGRATED_ERROR_TITLE[q])
    _legend(fig, [(kn_text(kn), *styles[kn]) for kn in kns], KN_LABEL)
    return _save(fig, out_dir, stem)


def _moment_ratios(moments: pd.DataFrame, item: str) -> pd.DataFrame:
    """|M| sim (whole plate) over |M| Cai per case, for one pivot."""
    d = moments[moments["item"] == item].copy()
    d["M"] = np.sqrt(d["Mx"] ** 2 + d["My"] ** 2 + d["Mz"] ** 2)
    sim = d[d["source"] == "sim_whole"].set_index("case")
    cai = d[d["source"] == "cai"].set_index("case")["M"]
    sim["ratio"] = sim["M"] / cai.reindex(sim.index).replace(0.0, np.nan)
    return sim.reset_index()


def _moments(moments: pd.DataFrame, out_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), constrained_layout=True, sharex=True)
    panels = (("wing_root", r"$|M_{\mathrm{root}}|/|M_{\mathrm{root},C}|$",
               "Wing-Root Moment"),
              ("station_cm", r"$|M_{\mathrm{cm}}|/|M_{\mathrm{cm},C}|$",
               "Center-of-Mass Moment"))
    for ax, (item, label, title) in zip(axes[0], panels):
        ratios = _moment_ratios(moments, item)
        for zd, d in ratios.groupby("zd"):
            _vs_kn(ax, d, "ratio", *standoff_style(zd))
        ax.axhline(1.0, color="0.5", lw=0.5)
        ax.set_ylabel(label)
        _panel_title(ax, title)
        if item in set(moments.loc[moments["placeholder"].astype(bool), "item"]):
            ax.text(0.97, 0.05, "placeholder pivot", transform=ax.transAxes, ha="right",
                    va="bottom", color="0.4")
    for ax, (item, label, title) in zip(
            axes[1], (("half_y", r"$y_{cp}/H$", "y Center of Pressure"),
                      ("half_z", r"$z_{cp}/H$", "z Center of Pressure"))):
        d = moments[moments["item"] == item]
        for (zd, source), part in d[d["source"].isin(["sim_whole", "cai"])].groupby(["zd", "source"]):
            _vs_kn(ax, part, "s_cp_over_H", *standoff_style(zd),
                   ls="-" if source == "sim_whole" else "--")
        ax.set_ylabel(label)
        ax.set_xlabel(KN_LABEL)
        _panel_title(ax, title)
    for ax in axes.flat:
        ax.set_xscale("log")
    _legend(fig, _zd_entries(moments), ZD_LABEL, _kind_handles())
    return _save(fig, out_dir, "moments")


def draw_all(lines: pd.DataFrame, faces: pd.DataFrame, totals: pd.DataFrame,
             integrated: pd.DataFrame, moments: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for zd in sorted(lines["zd"].unique()):
        for line in LINES:
            d = lines[(lines["zd"] == zd) & (lines["line"] == line)]
            title = rf"$z/D = {zd:g}$"
            paths += _line_figure(d, line, "kn", "profiles", title, out_dir,
                                  f"zD{zd:g}_profiles_{line}")
            paths += _line_figure(d, line, "kn", "errors", title, out_dir,
                                  f"zD{zd:g}_error_{line}")
        paths += _face_error(faces, zd, out_dir)
    for kn in sorted(lines["kn"].unique(), reverse=True):
        for line in LINES:
            d = lines[(lines["kn"] == kn) & (lines["line"] == line)]
            title = rf"$\mathrm{{Kn}}_e = ${kn_text(kn)}"
            paths += _line_figure(d, line, "zd", "profiles", title, out_dir,
                                  f"{kn_tag(kn)}_profiles_{line}")
            paths += _line_figure(d, line, "zd", "errors", title, out_dir,
                                  f"{kn_tag(kn)}_error_{line}")
    paths += _total_lines(totals, out_dir)
    paths += _total_face(totals, out_dir)
    paths += _integrated(integrated, out_dir)
    paths += _integrated_error_vs_standoff(integrated, out_dir)
    paths += _integrated_error_vs_standoff(integrated, out_dir, limit=100.0,
                                           stem="integrated_error_vs_standoff_pm100")
    paths += _moments(moments, out_dir)
    return paths
