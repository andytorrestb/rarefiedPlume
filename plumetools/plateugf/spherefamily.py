"""The sphere profiles of every Kn case side by side, normalised by Cai.

Reads what :func:`plumetools.plateugf.diagnostics.compare` writes for each case
(``results/diagnostics/<Kn>/sphere_profiles.csv`` and ``angular.csv``) and puts
numbers on two separate effects, per Kn and sphere radius:

* ``rms_ln_free`` -- what collisions do to the plume: the RMS over θ of
  ln(n_free / n_Cai), weighted by Cai's mass flux through each θ bin
  (dm/dΩ × the bin's solid angle), so the near-empty edge does not dominate;
* ``theta10`` -- how far up the plume the plate reaches: the smallest θ where
  n_plate / n_free > 1.1 (at least 10 % of the gas there is plate-related);
  NaN if never;
* ``backflow`` -- inward over outward mass flow through the sphere in the plate
  case, from the angular tally (molecules counted, not averaged);
* ``ur_axis_ratio`` -- U_r plate / U_r free on the axis (first θ bin);
* ``theta50_*``, ``theta90_*`` -- the angles enclosing 50 / 90 % of the outward
  mass flow through the sphere (free twin, plate case, Cai), from the angular
  tally: how wide the plume spreads;
* ``alpha_free`` -- the free plume's net turning: the Cai-mass-flux-weighted mean
  of α_free − α_Cai [deg], α the flow angle from straight outward flight
  (positive = bending away from the axis). NaN for profiles written before α.

Profiles are the mean of the y- and z-plane arcs.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

#: n_plate / n_free above this marks plate-related gas (θ10).
PLATE_RATIO = 1.1


def kn_value(name: str) -> float:
    """``Kn0p01`` -> 0.01, ``Kn100`` -> 100."""
    match = re.fullmatch(r"Kn([0-9]+(?:p[0-9]+)?)", name)
    if not match:
        raise ValueError(f"not a Kn case name: {name!r}")
    return float(match.group(1).replace("p", "."))


def load(results_dir: Path) -> dict[str, dict]:
    """Every ``Kn*`` directory with both CSVs, ordered by Kn; others are skipped
    with a note."""
    cases = {}
    for d in sorted(Path(results_dir).iterdir()):
        if not d.is_dir() or not re.fullmatch(r"Kn[0-9]+(?:p[0-9]+)?", d.name):
            continue
        prof, ang = d / "sphere_profiles.csv", d / "angular.csv"
        if not (prof.is_file() and ang.is_file()):
            print(f"    {d.name}: skipped (no {'sphere_profiles.csv' if not prof.is_file() else 'angular.csv'};"
                  f" run diagnostics compare with the sphere fields)")
            continue
        p = pd.read_csv(prof)
        mean = p.groupby(["case", "radius", "theta"], as_index=False).mean(numeric_only=True)
        rays = d / "ray_profiles.csv"
        if not rays.is_file():
            print(f"    {d.name}: no ray_profiles.csv (compared before the ray profiles): not in ray-family")
        cases[d.name] = {"kn": kn_value(d.name), "profiles": mean, "angular": pd.read_csv(ang),
                         "rays": pd.read_csv(rays) if rays.is_file() else None}
    return dict(sorted(cases.items(), key=lambda kv: kv[1]["kn"]))


def _one(df: pd.DataFrame, case: str, radius: float) -> pd.DataFrame:
    return df[(df["case"] == case) & (df["radius"] == radius)].sort_values("theta").reset_index(drop=True)


def spread(angular: pd.DataFrame, radius: float, column: str, *, case: str = "free") -> tuple[float, float]:
    """θ50 and θ90 [deg] of ``column`` (dm/dΩ) through the sphere of ``radius`` in
    ``case``: the cumulative Σ dm/dΩ ΔΩ from the axis, linear within a bin. NaN when
    the total is not positive."""
    a = angular[(angular["case"] == case) & (angular["R_m"] == radius)].sort_values("theta_lo")
    if a.empty:
        return float("nan"), float("nan")
    domega = np.cos(np.radians(a["theta_lo"])) - np.cos(np.radians(a["theta_hi"]))
    cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a[column].to_numpy() * domega.to_numpy()))])
    if not cum[-1] > 0:
        return float("nan"), float("nan")
    edges = np.concatenate([[a["theta_lo"].iloc[0]], a["theta_hi"].to_numpy()])
    return tuple(float(np.interp(q * cum[-1], cum, edges)) for q in (0.5, 0.9))


def metrics(case: dict) -> pd.DataFrame:
    """The four numbers per sphere radius of one Kn case."""
    prof, ang = case["profiles"], case["angular"]
    rows = []
    for radius in sorted(prof["radius"].unique()):
        free, plate = _one(prof, "free", radius), _one(prof, "plate", radius)
        a_free = ang[(ang["case"] == "free") & (ang["R_m"] == radius)].sort_values("theta_lo")
        a_plate = ang[(ang["case"] == "plate") & (ang["R_m"] == radius)].sort_values("theta_lo")
        domega = np.cos(np.radians(a_free["theta_lo"])) - np.cos(np.radians(a_free["theta_hi"]))
        weight = (a_free["dmdOmega_cai"] * domega).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ln = np.log(free["n"].to_numpy() / free["n_cai"].to_numpy())
            ratio = plate["n"].to_numpy() / free["n"].to_numpy()
        k = min(len(ln), len(weight))
        ok = np.isfinite(ln[:k]) & np.isfinite(weight[:k]) & (weight[:k] > 0)
        rms = float(np.sqrt(np.sum(weight[:k][ok] * ln[:k][ok] ** 2) / np.sum(weight[:k][ok]))) \
            if ok.any() else float("nan")
        above = np.flatnonzero(np.isfinite(ratio) & (ratio > PLATE_RATIO))
        theta10 = float(plate["theta"].iloc[above[0]]) if above.size else float("nan")
        dom_p = np.cos(np.radians(a_plate["theta_lo"])) - np.cos(np.radians(a_plate["theta_hi"]))
        out = float(np.nansum(a_plate["dmdOmega_out"] * dom_p))
        back = float(np.nansum(a_plate["dmdOmega_in"] * dom_p)) / out if out > 0 else float("nan")
        if "alpha" in free and "alpha_cai" in free:
            d_alpha = (free["alpha"] - free["alpha_cai"]).to_numpy()
            ok_a = np.isfinite(d_alpha[:k]) & np.isfinite(weight[:k]) & (weight[:k] > 0)
            alpha_free = float(np.sum(weight[:k][ok_a] * d_alpha[:k][ok_a]) / np.sum(weight[:k][ok_a])) \
                if ok_a.any() else float("nan")
        else:
            alpha_free = float("nan")
        spreads = {}
        for label, column, kind in (("free", "dmdOmega_out", "free"), ("plate", "dmdOmega_out", "plate"),
                                    ("cai", "dmdOmega_cai", "free")):
            spreads[f"theta50_{label}"], spreads[f"theta90_{label}"] = spread(ang, radius, column, case=kind)
        u_free, u_plate = free["U_r"].iloc[0], plate["U_r"].iloc[0]
        rows.append({"kn": case["kn"], "radius": float(radius), "rms_ln_free": rms, "theta10": theta10,
                     "backflow": back,
                     "ur_axis_ratio": float(u_plate / u_free) if u_free else float("nan"),
                     **spreads, "alpha_free": alpha_free})
    return pd.DataFrame(rows)


def write(results_dir: Path, out_dir: Path | None = None) -> Path:
    """``sphere_family.csv``, ``sphere-family-{plate,free}[-raw].png``, ``ray-family-plate.png``,
    ``ray-family-free.png`` and
    ``loads-time-family.png`` in ``results_dir/family``
    (or ``out_dir``); the CSV path. FileNotFoundError when no case is complete."""
    from plumetools.plateugf import diagplots
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir / "family"
    cases = load(results_dir)
    if not cases:
        raise FileNotFoundError(f"{results_dir}: no Kn case with sphere_profiles.csv and angular.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.concat([metrics(c).assign(case=name) for name, c in cases.items()], ignore_index=True)
    csv = out_dir / "sphere_family.csv"
    table.to_csv(csv, index=False)
    for kind in ("plate", "free"):
        diagplots.sphere_family(cases, out_dir / f"sphere-family-{kind}.png", kind=kind)
        diagplots.sphere_family(cases, out_dir / f"sphere-family-{kind}-raw.png", kind=kind, raw=True)
    for kind in ("plate", "free"):
        diagplots.ray_family(cases, out_dir / f"ray-family-{kind}.png", kind=kind)
        diagplots.ray_family(cases, out_dir / f"ray-family-{kind}-raw.png", kind=kind, raw=True)
    from plumetools.plateugf import loadstime
    diagplots.loads_time_family(loadstime.load_family(results_dir), out_dir / "loads-time-family.png")
    return csv
