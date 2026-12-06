r"""Collisional flow correction factors: DSMC plate loads over Cai's collisionless ones.

The final data product of the plate-unigas sweep. For every (Kn_e, H/D) of the
study matrix, the factor that maps a collisionless plate load (Cai's plume on a
fully diffuse plate, :mod:`plumetools.plateugf.caiplate`) onto the uniGasFoam
hybrid USP-DSMC one:

    force    F_x            full-plate normal force
    shear    int |tau| dA   full-plate shear magnitude (the vector sum cancels by symmetry)
    heat     Q              full-plate heat load
    moment   M_half         half-span bending moment about the plate centreline, sum y F_x
                            over y > 0 (a root moment at the plate edge carries the
                            force factor exactly, so it adds nothing)

plus the centre of pressure of one plate quadrant (y > 0, z > 0), (y_cp, z_cp):
the whole plate's sits at its centre by symmetry. y is the span, z the chord.
The quadrant's y_cp equals the y > 0 half's (and z_cp the z > 0 half's) by the
mirror symmetry, so both come from the ``half_y`` / ``half_z`` rows of
``moments.csv``. Cai's centre of pressure does not depend on Kn_e: one
reference row per H/D.

Built from the family tables (``integrated.csv``, ``moments.csv``) by
:func:`plumetools.plateugf.family.write_outputs`, so every rerun of
``python -m plumetools.plateugf.family`` refreshes it. Cases of the study
matrix not yet post-processed stay in the tables as *pending*.

Writes ``correction_factors.csv`` (long), ``centre_of_pressure.csv``,
``correction_factors.md`` (the tables as text) and the figure
``correction_factors.{png,pdf}``.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY = ROOT / "cases" / "plate-unigas" / "study.yaml"
TITLE = "Collisional Flow Correction Factor"

# load -> (title, symbol, source table, selector)
LOADS = {
    "force": ("Normal Force", r"F_x"),
    "shear": ("Shear Force", r"F_\tau"),
    "heat": ("Heat Load", r"Q"),
    "moment": ("Bending Moment", r"M_{1/2}"),
}
_INTEGRATED_QUANTITY = {"force": "Fx_N", "shear": "tau_int_N", "heat": "Q_W"}


def study_grid(study: Path | None = DEFAULT_STUDY) -> tuple[list[float], list[float]]:
    """The study matrix: Kn_e (descending) and H/D (ascending), or empty lists
    when the study file is missing or unreadable."""
    try:
        data = yaml.safe_load(Path(study).read_text(encoding="utf-8"))
        kns = sorted({float(c["Kn"]) for c in data["kn_cases"]}, reverse=True)
        zds = sorted({float(z) for z in data["standoffs_over_D"]})
        return kns, zds
    except (OSError, TypeError, KeyError, ValueError, yaml.YAMLError):
        return [], []


def _grid(tables, study) -> tuple[list[float], list[float]]:
    kns, zds = study_grid(study) if study is not None else ([], [])
    for t in tables:
        if len(t):
            kns += [k for k in t["kn"].unique() if not np.isclose(kns, k).any()]
            zds += [z for z in t["zd"].unique() if not np.isclose(zds, z).any()]
    return sorted(set(kns), reverse=True), sorted(set(zds))


def _pick(table: pd.DataFrame, kn: float, zd: float) -> pd.DataFrame:
    return table[np.isclose(table["kn"], kn) & np.isclose(table["zd"], zd)]


def correction_table(integrated: pd.DataFrame, moments: pd.DataFrame,
                     study: Path | None = DEFAULT_STUDY) -> pd.DataFrame:
    """One row per load x Kn_e x H/D of the study matrix: ``factor`` = DSMC / Cai
    (whole plate), NaN and ``pending`` where the case is not post-processed."""
    kns, zds = _grid((integrated, moments), study)
    whole = integrated[integrated["scope"] == "whole"]
    rows = []
    for load in LOADS:
        for kn in kns:
            for zd in zds:
                factor, leg = math.nan, None
                if load == "moment":
                    m = _pick(moments, kn, zd)
                    m = m[m["item"] == "half_y"].set_index("source")
                    if {"sim_whole", "cai"} <= set(m.index):
                        sim, cai = m.loc["sim_whole", "M_half_Nm"], m.loc["cai", "M_half_Nm"]
                        factor = sim / cai if cai else math.nan
                        leg = m.loc["sim_whole", "leg"]
                else:
                    r = _pick(whole, kn, zd)
                    r = r[r["quantity"] == _INTEGRATED_QUANTITY[load]]
                    if len(r):
                        factor, leg = float(r["ratio"].iloc[0]), r["leg"].iloc[0]
                rows.append({"load": load, "kn": kn, "zd": zd, "factor": factor,
                             "leg": leg, "pending": leg is None})
    return pd.DataFrame(rows)


def cop_table(moments: pd.DataFrame, study: Path | None = DEFAULT_STUDY) -> pd.DataFrame:
    """Quadrant centre of pressure (y_cp, z_cp) [m]: per H/D one ``cai`` row
    (kn NaN) and one ``dsmc`` row per Kn_e of the study matrix."""
    kns, zds = _grid((moments,), study)
    rows = []

    def centre(part: pd.DataFrame, source: str):
        s = part[part["source"] == source].set_index("item")
        if not {"half_y", "half_z"} <= set(s.index):
            return None
        return float(s.loc["half_y", "s_cp_m"]), float(s.loc["half_z", "s_cp_m"]), \
            s.loc["half_y", "leg"]

    for zd in zds:
        cai = None
        for kn in kns:                     # Cai's is Kn_e-independent: any case of this H/D
            cai = cai or centre(_pick(moments, kn, zd), "cai")
        rows.append({"source": "cai", "kn": math.nan, "zd": zd,
                     "y_cp_m": cai[0] if cai else math.nan,
                     "z_cp_m": cai[1] if cai else math.nan, "leg": None, "pending": cai is None})
        for kn in kns:
            sim = centre(_pick(moments, kn, zd), "sim_whole")
            rows.append({"source": "dsmc", "kn": kn, "zd": zd,
                         "y_cp_m": sim[0] if sim else math.nan,
                         "z_cp_m": sim[1] if sim else math.nan,
                         "leg": sim[2] if sim else None, "pending": sim is None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# text tables
# --------------------------------------------------------------------------- #

def _kn_plain(kn: float) -> str:
    return f"{kn:g}"


def _mark(leg) -> str:
    return "" if leg is None or pd.isna(leg) or leg == "sampling" else "†"


def markdown(corr: pd.DataFrame, cop: pd.DataFrame) -> str:
    zds = sorted(corr["zd"].unique())
    kns = sorted(corr["kn"].unique(), reverse=True)
    head = "| Kn_e \\ H/D | " + " | ".join(f"{z:g}" for z in zds) + " |\n"
    rule = "|---" * (len(zds) + 1) + "|\n"
    out = [f"# {TITLE}\n",
           "DSMC (uniGasFoam hybrid USP-DSMC) / Cai collisionless, whole plate. "
           "Generated by `python -m plumetools.plateugf.family`; do not edit.\n"]
    for load, (title, _) in LOADS.items():
        out.append(f"\n## {title}\n\n" + head + rule)
        d = corr[corr["load"] == load]
        for kn in kns:
            cells = []
            for zd in zds:
                r = _pick(d, kn, zd).iloc[0]
                cells.append("pending" if r["pending"] else f"{r['factor']:.3f}{_mark(r['leg'])}")
            out.append(f"| {_kn_plain(kn)} | " + " | ".join(cells) + " |\n")
    out.append("\n## Centre of pressure, plate quadrant (y_cp, z_cp) [m]\n\n" + head + rule)
    for kn in [math.nan] + kns:
        label = "Cai (collisionless)" if math.isnan(kn) else _kn_plain(kn)
        cells = []
        for zd in zds:
            part = cop[np.isclose(cop["zd"], zd)]
            r = part[part["source"] == "cai"].iloc[0] if math.isnan(kn) else \
                part[np.isclose(part["kn"].fillna(-1), kn)].iloc[0]
            cells.append("pending" if r["pending"] else
                         f"({r['y_cp_m']:.3f}, {r['z_cp_m']:.3f}){_mark(r['leg'])}")
        out.append(f"| {label} | " + " | ".join(cells) + " |\n")
    out.append("\n† post-processed from the startup leg, not the sampling leg.\n")
    return "".join(out)


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #

def _factor_limit(values: np.ndarray) -> float:
    """Half-width of the colour scale about 1: the largest |factor - 1| rounded
    up to 0.05, at least 0.05."""
    v = values[np.isfinite(values)]
    dev = float(np.abs(v - 1.0).max()) if v.size else 0.0
    return max(0.05, math.ceil(dev / 0.05 - 1e-9) * 0.05)


def _subtle_diverging(matplotlib, lo: float = 0.15, hi: float = 0.85, wash: float = 0.25):
    """RdBu (red below 1, blue above), its darkest ends trimmed and washed
    toward white, so the shading supports the printed values without
    competing with them."""
    from matplotlib.colors import ListedColormap
    colours = matplotlib.colormaps["RdBu"](np.linspace(lo, hi, 256))
    colours[:, :3] = (1.0 - wash) * colours[:, :3] + wash
    return ListedColormap(colours, name="RdBu_subtle")


def _text_colour(rgba) -> str:
    r, g, b = rgba[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else "#1a1a1a"


def _table_axes(ax, kns, zds, row_labels):
    ax.set_xlim(0, len(zds)); ax.set_ylim(len(row_labels), 0)
    ax.set_xticks(np.arange(len(zds)) + 0.5)
    ax.set_xticklabels([f"{z:g}" for z in zds])
    ax.set_yticks(np.arange(len(row_labels)) + 0.5)
    ax.set_yticklabels(row_labels)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.tick_params(length=0, which="both", top=False, bottom=False, left=False, right=False,
                   labeltop=True, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.annotate(r"$\mathrm{Kn}_e \;\backslash\; H/D$", xy=(0, 1), xycoords="axes fraction",
                xytext=(-6, 3.5), textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color="#4d4d4d")
    for i in range(len(zds) + 1):
        ax.axvline(i, color="white", lw=1.5)
    for j in range(len(row_labels) + 1):
        ax.axhline(j, color="white", lw=1.5)


def _pending_cell(ax, i, j):
    import matplotlib.patches as mpatches
    ax.add_patch(mpatches.Rectangle((i, j), 1, 1, facecolor="#f2f2f2", edgecolor="#bdbdbd",
                                    hatch="////", lw=0, zorder=0))
    ax.text(i + 0.5, j + 0.5, "pending", ha="center", va="center", fontsize=7,
            color="#7f7f7f", style="italic",
            bbox={"facecolor": "#f2f2f2", "edgecolor": "none", "pad": 1.0})


def draw(corr: pd.DataFrame, cop: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    from plumetools.cai2012ugf.familyplots import STYLE, _save, kn_text

    plt.rcParams.update(STYLE)
    zds = sorted(corr["zd"].unique())
    kns = sorted(corr["kn"].unique(), reverse=True)
    kn_labels = [kn_text(k) for k in kns]
    half = _factor_limit(corr["factor"].to_numpy(dtype=float))
    norm = TwoSlopeNorm(vcenter=1.0, vmin=1.0 - half, vmax=1.0 + half)
    cmap = _subtle_diverging(matplotlib)

    n_rows = len(kns)
    fig = plt.figure(figsize=(7.2, 2.8 + 0.3 * (3 * n_rows + 1)))
    grid = fig.add_gridspec(3, 3, height_ratios=[n_rows, n_rows, n_rows + 1],
                            width_ratios=[1, 1, 0.045], hspace=0.38, wspace=0.42)
    tags = "abcdef"
    for k, (load, (title, symbol)) in enumerate(LOADS.items()):
        ax = fig.add_subplot(grid[k // 2, k % 2])
        d = corr[corr["load"] == load]
        _table_axes(ax, kns, zds, kn_labels)
        for j, kn in enumerate(kns):
            for i, zd in enumerate(zds):
                r = _pick(d, kn, zd).iloc[0]
                if r["pending"]:
                    _pending_cell(ax, i, j)
                    continue
                colour = cmap(norm(r["factor"]))
                ax.add_patch(matplotlib.patches.Rectangle((i, j), 1, 1, facecolor=colour,
                                                          lw=0, zorder=0))
                ax.text(i + 0.5, j + 0.5, f"{r['factor']:.3f}{_mark(r['leg'])}", ha="center",
                        va="center", fontsize=8.5, color=_text_colour(colour))
        ax.set_title(rf"({tags[k]}) {title}   ${symbol}^{{\mathrm{{DSMC}}}}"
                     rf"/{symbol}^{{\mathrm{{C}}}}$", fontsize=9, loc="left", pad=4)

    # centre of pressure: full width, Cai reference row on top
    ax = fig.add_subplot(grid[2, :2])
    labels = [r"Cai (collisionless)"] + kn_labels
    _table_axes(ax, kns, zds, labels)
    for j, kn in enumerate([math.nan] + kns):
        for i, zd in enumerate(zds):
            part = cop[np.isclose(cop["zd"], zd)]
            r = part[part["source"] == "cai"].iloc[0] if math.isnan(kn) else \
                part[np.isclose(part["kn"].fillna(-1), kn)].iloc[0]
            if r["pending"]:
                _pending_cell(ax, i, j)
                continue
            shade = "#e8eef5" if math.isnan(kn) else ("#fafafa" if j % 2 else "#f0f0f0")
            ax.add_patch(matplotlib.patches.Rectangle((i, j), 1, 1, facecolor=shade, lw=0,
                                                      zorder=0))
            ax.text(i + 0.5, j + 0.5, f"({r['y_cp_m']:.3f}, {r['z_cp_m']:.3f}){_mark(r['leg'])}",
                    ha="center", va="center", fontsize=8.5, color="#1a1a1a",
                    style="italic" if math.isnan(kn) else "normal")
    ax.axhline(1, color="#4d4d4d", lw=0.8)
    ax.set_title(r"(e) Centre of Pressure, plate quadrant   $(y_{cp},\ z_{cp})$ [m]",
                 fontsize=9, loc="left", pad=4)

    fig.suptitle(TITLE, fontsize=12, fontweight="bold", y=0.995)
    cax = fig.add_subplot(grid[0:2, 2])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    step = 0.1 if half <= 0.5 else 0.2
    bar.set_ticks(np.round(np.arange(1 - half, 1 + half + 1e-9, step) / step) * step)
    bar.ax.tick_params(labelsize=7, length=2, right=True, left=False)
    bar.outline.set_linewidth(0.4)
    bar.set_label("DSMC / collisionless", fontsize=8)

    note = ("Factor = uniGasFoam hybrid USP-DSMC / Cai collisionless plume on a diffuse 300 K "
            "plate, integrated over the whole plate.\n"
            r"$F_x$ normal force;  $F_\tau$ shear magnitude $|\tau|$ integrated over the plate;  $Q$ heat load;"
            "\n"
            r"$M_{1/2}$ bending moment of the half plate $y>0$ about the plate centreline."
            "\n(e) quadrant $y,z>0$ from the plate centre, $y$ span, $z$ chord; "
            "the whole plate's centre of pressure is its centre by symmetry."
            "\n" r"At $\mathrm{Kn}_e = 100$ every factor is about 1.006: "
            "the residual offset between solver and model.")
    if (corr["leg"].dropna() != "sampling").any() or (cop["leg"].dropna() != "sampling").any():
        note += "\n† post-processed from the startup leg."
    fig.text(0.07, 0.005, note, ha="left", va="bottom", fontsize=6.5, color="#4d4d4d",
             linespacing=1.4)
    fig.subplots_adjust(top=0.93, bottom=0.10, left=0.17, right=0.93)
    return _save(fig, Path(out_dir), "correction_factors")


def write(integrated: pd.DataFrame, moments: pd.DataFrame, out_dir: Path, *,
          draw_figure: bool = True, study: Path | None = DEFAULT_STUDY) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corr, cop = correction_table(integrated, moments, study), cop_table(moments, study)
    paths = [out_dir / "correction_factors.csv", out_dir / "centre_of_pressure.csv",
             out_dir / "correction_factors.md"]
    corr.to_csv(paths[0], index=False)
    cop.to_csv(paths[1], index=False)
    paths[2].write_text(markdown(corr, cop), encoding="utf-8")
    if draw_figure:
        paths += draw(corr, cop, out_dir)
    return paths
