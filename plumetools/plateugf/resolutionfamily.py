"""The resolution report (:mod:`plumetools.plateugf.resolution`) across a sweep.

One row per (case, region) from every ``Cases/<case>/results/resolution.yaml``,
written as ``resolution_family.csv``, and Kn x stand-off heatmaps of the
fractions of cells over each limit, for the regions where the plate matters.
Cases without a report are skipped.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from plumetools.plateugf.familyplots import kn_tag

_NAME = re.compile(r"^Kn(\d+(?:p\d+)?)_(?:zD(\d+)|(free))$")
HEATMAP_REGIONS = ("impingement", "wall", "all")
HEATMAP_METRICS = {
    "dsmc_spacing_frac_over": "DSMC cells over the spacing/mfp gate",
    "usp_G_frac_over": "USP cells over the gradient-number limit",
    "usp_split_flagged_frac": "USP cells with unsmoothed sampled Kn_GLL > breakdown_max",
}


def parse_name(name: str) -> tuple[float, float]:
    """``Kn0p01_zD25`` -> (0.01, 25.0); ``Kn1_free`` -> (1.0, inf)."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"not a plate-unigas case name: {name}")
    kn = float(m.group(1).replace("p", "."))
    return kn, (math.inf if m.group(3) else float(m.group(2)))


def _get(stats, key):
    value = (stats or {}).get(key)
    return np.nan if value is None else float(value)


def family_table(cases_dir: Path) -> pd.DataFrame:
    """Every case's report, one row per region."""
    rows = []
    for path in sorted(Path(cases_dir).glob("*/results/resolution.yaml")):
        case = path.parent.parent.name
        try:
            kn, zd = parse_name(case)
        except ValueError:
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for region, r in (doc.get("regions") or {}).items():
            d, u = r["dsmc"], r["usp"]
            spacing, g = d["effective_spacing_over_mfp"], u["gradient_number"]
            rows.append({
                "case": case, "kn": kn, "zd": zd, "region": region,
                "dsmc_cells": d["cells"], "usp_cells": u["cells"], "excluded": r["excluded"],
                "dsmc_spacing_p95": _get(spacing, "p95"), "dsmc_spacing_max": _get(spacing, "max"),
                "dsmc_spacing_frac_over": _get(spacing, "fraction_over_limit"),
                "dsmc_frac_over_sub_cell_target": (np.nan if d["fraction_over_sub_cell_target"] is None
                                                   else float(d["fraction_over_sub_cell_target"])),
                "dsmc_dt_tau_max": _get(d["time_step_mct_ratio"], "max"),
                "dsmc_below_min_particles": d["cells_below_particle_minimum"],
                "usp_G_p95": _get(g, "p95"), "usp_G_max": _get(g, "max"),
                "usp_G_frac_over": _get(g, "fraction_over_limit"),
                "usp_split_flagged_frac": (np.nan if u["split_flagged_fraction"] is None
                                           else float(u["split_flagged_fraction"])),
                "usp_kn_gll_sampled_p95": _get(u.get("kn_gll_sampled"), "p95"),
                "usp_kn_gll_solver_p95": _get(u.get("kn_gll_solver"), "p95"),
                "wall_extent_over_mfp_p95": _get(r.get("wall_normal_extent_over_mfp"), "p95"),
            })
    return pd.DataFrame(rows)


def draw_heatmaps(table: pd.DataFrame, out_dir: Path) -> list[Path]:
    """``resolution-<metric>-<region>.png``: Kn (rows) x stand-off (columns)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kns = sorted(table.kn.unique(), reverse=True)
    zds = sorted(table.zd.unique())
    written = []
    for region in HEATMAP_REGIONS:
        sub = table[table.region == region]
        for metric, title in HEATMAP_METRICS.items():
            grid = np.full((len(kns), len(zds)), np.nan)
            for _, row in sub.iterrows():
                grid[kns.index(row.kn), zds.index(row.zd)] = row[metric]
            figure, axes = plt.subplots(figsize=(1.2 * len(zds) + 2.5, 0.7 * len(kns) + 1.8))
            image = axes.imshow(np.ma.masked_invalid(grid), vmin=0.0, vmax=1.0, cmap="Reds")
            for i in range(len(kns)):
                for j in range(len(zds)):
                    text = "-" if np.isnan(grid[i, j]) else f"{grid[i, j]:.2g}"
                    axes.text(j, i, text, ha="center", va="center", fontsize=8)
            axes.set_xticks(range(len(zds)), ["free" if math.isinf(z) else f"{z:g}" for z in zds])
            axes.set_yticks(range(len(kns)), [kn_tag(k) for k in kns])
            axes.set_xlabel("stand-off z/D")
            axes.set_title(f"{title}\nregion: {region}", fontsize=9)
            figure.colorbar(image, ax=axes, label="fraction of cells")
            figure.tight_layout()
            path = out_dir / f"resolution-{metric}-{region}.png"
            figure.savefig(path, dpi=130)
            plt.close(figure)
            written.append(path)
    return written


def run(cases_dir: Path, out_dir: Path) -> list[Path]:
    """Write the CSV and the heatmaps; return their paths."""
    table = family_table(cases_dir)
    if table.empty:
        raise ValueError(f"no results/resolution.yaml under {cases_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "resolution_family.csv"
    table.to_csv(csv, index=False)
    return [csv, *draw_heatmaps(table, out_dir)]
