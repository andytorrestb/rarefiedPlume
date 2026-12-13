"""Does the mesh and time step resolve a hybrid USP-DSMC plate case?

Plan: docs/superpowers/plans/2026-12-13-plate-resolution-check.md. Ground:
Vasileiadis et al. 2025, *uniGasFoam*, CPC 310:109532 (§2.2, §3.4-3.5).

The criterion depends on the cell's collision model (``uniGasCollisionModelId``):

* **DSMC** (id 1) keeps the classic limits: the effective collision spacing
  over the mean free path (:func:`plumetools.cai2012ugf.verdict.
  effective_spacing_over_mfp`, which accounts for sparse sub-cells), the time
  step over the mean collision time, and the particles per cell.
* **USP** (id 0) may use cells larger than the mean free path and a time
  step larger than the collision time, but its second-order accuracy needs the
  cell to resolve the macroscopic gradients. The **cell gradient number**
  ``G = h max(|grad rho|/rho, |grad T|/T, |grad U|/max(|U|, u0))`` with ``h`` the
  largest cell extent is judged against :data:`USP_GRADIENT_LIMIT`.
* **The split itself:** the solver's ``KnGLL`` is smoothed and time-averaged,
  so a coarse cell can hide a steep gradient and be made USP. Kn_GLL is
  recomputed here from the long-time sampled means, without smoothing; a USP
  cell above ``breakdown_max`` is flagged. The solver also time-averages and
  refines its split, so the flag over-counts near the threshold: read it with
  the ``kn_gll_sampled`` and ``kn_gll_solver`` distributions beside it.

Gradients use the solver's stencil (``localKnudsen.C``): per cell, the largest
``|dQ| / |dc|`` over its face neighbours. A pair is skipped unless both cells
hold gas. Cells without gas, with a sentinel mean free path, or with an
unknown model id are excluded from every metric and counted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from plumetools.cai2012ugf.verdict import SENTINEL, _stats, effective_spacing_over_mfp
from plumetools.plateugf.viz import regions as axial_regions

#: Largest accepted USP cell gradient number (provisional, owner to confirm).
USP_GRADIENT_LIMIT = 0.2
K_B = 1.380649e-23
REGIONS = ("plume", "impingement", "wall", "downstream", "all")


def face_gradients(centres, owner, neighbour, values, valid) -> np.ndarray:
    """Per cell, the largest |dvalue|/|dcentre| over face neighbours (0 if none)."""
    centres = np.asarray(centres, dtype=float).reshape(-1, 3)
    values = np.asarray(values, dtype=float).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    owner = np.asarray(owner, dtype=np.int64)[: len(neighbour)]
    neighbour = np.asarray(neighbour, dtype=np.int64)
    out = np.zeros(values.size)
    ok = valid[owner] & valid[neighbour]
    o, n = owner[ok], neighbour[ok]
    distance = np.linalg.norm(centres[n] - centres[o], axis=1)
    grad = np.abs(values[n] - values[o]) / distance
    np.maximum.at(out, o, grad)
    np.maximum.at(out, n, grad)
    return out


def relative_gradients(centres, owner, neighbour, *, rho_n, temperature, velocity,
                       molecular_mass_kg: float) -> np.ndarray:
    """``(n, 3)``: |grad rho|/rho, |grad T|/T, |grad U|/max(|U|, u0); NaN rows without gas."""
    rho = np.asarray(rho_n, dtype=float).reshape(-1)
    temp = np.asarray(temperature, dtype=float).reshape(-1)
    speed = np.linalg.norm(np.asarray(velocity, dtype=float).reshape(-1, 3), axis=1)
    gas = np.isfinite(rho) & (rho > 0.0) & np.isfinite(temp) & (temp > 0.0)
    out = np.full((rho.size, 3), np.nan)
    u0 = np.sqrt(2.0 * K_B * np.where(gas, temp, 0.0) / float(molecular_mass_kg))
    for col, (values, scale) in enumerate(((rho, rho), (temp, temp),
                                           (speed, np.maximum(speed, u0)))):
        grad = face_gradients(centres, owner, neighbour, values, gas)
        out[gas, col] = grad[gas] / scale[gas]
    return out


def region_masks(centres, *, standoff_m: float, wall_cells) -> dict:
    """Disjoint flow regions (plus ``all``) from the axial position and the wall cells."""
    x = np.asarray(centres, dtype=float).reshape(-1, 3)[:, 0]
    axial = axial_regions(x, standoff_m)
    wall = np.zeros(x.size, dtype=bool)
    wall[np.asarray(wall_cells, dtype=np.int64)] = True
    return {
        "plume": (axial["near_nozzle"] | axial["mid_plume"]) & ~wall,
        "impingement": axial["before_plate"] & ~wall,
        "wall": wall,
        "downstream": axial["beside_behind_plate"] & ~wall,
        "all": np.ones(x.size, dtype=bool),
    }


def _fraction(flags: np.ndarray):
    return float(flags.mean()) if flags.size else None


def assess_arrays(fields: dict, *, n0: float, limits: dict, regions: dict) -> dict:
    """Per-region resolution statistics. Pure: no files are read.

    Returns ``{"limits", "regions", "_cells"}``; ``_cells`` holds per-cell
    arrays for the figures and is not part of the written report.
    """
    ids = np.rint(np.asarray(fields["collision_model_id"], dtype=float))
    density = np.asarray(fields["number_density"], dtype=float)
    mfp = np.asarray(fields["mfp"], dtype=float)
    particles = np.asarray(fields["particles"], dtype=float)
    extents = np.asarray(fields["extents"], dtype=float).reshape(-1, 3)
    mct = np.asarray(fields["time_step_mct_ratio"], dtype=float)
    rel = np.asarray(fields["rel_grad"], dtype=float).reshape(-1, 3)

    gas = np.isfinite(density) & (density > 0.0)
    mfp_ok = np.isfinite(mfp) & (mfp > 0.0) & (mfp < SENTINEL)
    included = gas & mfp_ok & ((ids == 0.0) | (ids == 1.0))
    dsmc = included & (ids == 1.0)
    usp = included & (ids == 0.0)

    effective = effective_spacing_over_mfp(extents, fields["sub_cell_levels"], particles, mfp)
    max_rel = np.fmax.reduce(rel, axis=1)
    gradient = extents.max(axis=1) * max_rel
    kn_sampled = np.where(np.isfinite(max_rel), mfp * max_rel, np.nan)
    split = usp & (np.nan_to_num(kn_sampled) > limits["breakdown_max"])
    kn_solver = fields.get("kn_gll")
    kn_solver = None if kn_solver is None else np.asarray(kn_solver, dtype=float)
    mct_ok = np.isfinite(mct) & (mct < SENTINEL)
    above_floor = density / float(n0) >= float(limits["occupancy_floor_n_over_n0"])
    wall_ratio = extents[:, 0] / np.where(mfp_ok, mfp, np.nan)

    doc = {}
    for name, mask in regions.items():
        d, u = mask & dsmc, mask & usp
        counted = d & above_floor
        region = {
            "cells": int(mask.sum()),
            "excluded": int((mask & ~included).sum()),
            "dsmc": {
                "cells": int(d.sum()),
                "effective_spacing_over_mfp": _stats(effective[d],
                                                     limits["max_effective_spacing_over_mfp"]),
                "fraction_over_sub_cell_target": _fraction(
                    effective[d][np.isfinite(effective[d])] > limits["dsmc_sub_cell_target"]),
                "time_step_mct_ratio": _stats(mct[d & mct_ok], limits["max_time_step_mct_ratio"]),
                "particles_above_floor": _stats(particles[counted]),
                "cells_below_particle_minimum": int(
                    (particles[counted] < limits["min_particles_per_dsmc_cell"]).sum()),
            },
            "usp": {
                "cells": int(u.sum()),
                "gradient_number": _stats(gradient[u], limits["max_usp_gradient_number"]),
                "split_flagged": int((mask & split).sum()),
                "split_flagged_fraction": (float((mask & split).sum() / u.sum())
                                           if u.any() else None),
                # The flag compares an unsmoothed long-time Kn_GLL with breakdown_max;
                # the solver decides on a smoothed, time-averaged, refined one, so
                # both distributions are given to show how marginal the excess is.
                "kn_gll_sampled": _stats(kn_sampled[u], limits["breakdown_max"]),
                "kn_gll_solver": (None if kn_solver is None
                                  else _stats(kn_solver[u], limits["breakdown_max"])),
            },
        }
        if name == "wall":
            region["wall_normal_extent_over_mfp"] = _stats(wall_ratio[mask & included])
        doc[name] = region
    return {
        "limits": {k: float(v) for k, v in limits.items()},
        "regions": doc,
        "_cells": {
            "collision_model_id": np.where(included, ids, np.nan),
            "gradient_number": np.where(usp, gradient, np.nan),
            "effective_spacing_over_mfp": np.where(dsmc, effective, np.nan),
            "split_flagged": split,
        },
    }


# --------------------------------------------------------------------------- #
# reading a case
# --------------------------------------------------------------------------- #

#: A time is judged only if it holds these (Allpost writes C and V).
REQUIRED_FIELDS = ("C", "V", "uniGasCollisionModelId")
REPORT = Path("results") / "resolution.yaml"


def judged_time(case_dir: Path) -> str:
    """The newest time directory holding every one of :data:`REQUIRED_FIELDS`."""
    from plumetools.plateugf.post import PostError, _times
    case_dir = Path(case_dir)
    times = [name for _, name in _times(case_dir)]
    for name in reversed(times):
        if all((case_dir / name / f).is_file() for f in REQUIRED_FIELDS):
            return name
    if not times:
        raise PostError(f"{case_dir} has no time directory after 0")
    missing = [f for f in REQUIRED_FIELDS if not (case_dir / times[-1] / f).is_file()]
    raise PostError(f"no time in {case_dir} holds {', '.join(REQUIRED_FIELDS)}; "
                    f"the newest ({times[-1]}) lacks {', '.join(missing)} "
                    f"(Allpost writes C and V)")


def geometry_context(cfg) -> dict:
    """Stand-off, plate outline and wall patch of a plate case or of a free twin."""
    plate = cfg.plate
    if plate is None:
        standoff = float(cfg.meta["standoff_over_D"]) * float(cfg.nozzle.exit_diameter_m)
        outline, wall = None, None
    else:
        standoff = float(plate.standoff_m)
        outline = (standoff, standoff + float(plate.thickness_m),
                   0.5 * float(plate.size_y_m), 0.5 * float(plate.size_z_m))
        wall = cfg.mesh.patch_names["plate"]
    return {"standoff_m": standoff, "plate": outline, "wall_patch": wall,
            "label": str(cfg.meta.get("case_name", ""))}


def _limits(cfg, settings) -> dict:
    from plumetools.cai2012ugf.verdict import resolve_limits
    v = settings.verdict
    gates = resolve_limits(v, cfg.checks)
    return {
        "max_effective_spacing_over_mfp": gates["max_effective_spacing_over_mfp"],
        "dsmc_sub_cell_target": float(settings.adaptive.max_sub_cell_size_mfp_ratio),
        "max_time_step_mct_ratio": float(v.max_time_step_mct_ratio),
        "min_particles_per_dsmc_cell": gates["min_particles_per_dsmc_cell"],
        "occupancy_floor_n_over_n0": float(v.occupancy_floor_n_over_n0),
        "max_usp_gradient_number": USP_GRADIENT_LIMIT,
        "breakdown_max": float(settings.decomposition.breakdown_max),
    }


def check_case(case_dir: Path, time: str | None = None) -> dict:
    """Assess ``case_dir`` at ``time`` and write ``results/resolution.yaml``."""
    import yaml
    from plumetools.cai2012ugf.settings import load_settings
    from plumetools.cai2012ugf.verdict import _read, mesh_extents
    from plumetools.mesh.boundary import read_boundary
    from plumetools.nozzleplume import exitstate
    from plumetools.nozzleplume.config import load_case_config
    from plumetools.rarefaction.foam import _mesh_topology

    case_dir = Path(case_dir)
    cfg, settings = load_case_config(case_dir), load_settings(case_dir)
    ctx = geometry_context(cfg)
    time = time or judged_time(case_dir)
    t = case_dir / time
    f = settings.fields.mean_field

    owner, neighbour, _ = _mesh_topology(case_dir)
    extents = mesh_extents(case_dir)
    n = extents.shape[0]
    centres = _read(t, "C", n).reshape(-1, 3)
    rho = _read(t, f"rhoN_{f}", n)
    temperature = _read(t, f"translationalT_{f}", n)
    velocity = _read(t, f"UMean_{f}", n).reshape(-1, 3)
    wall_cells = np.empty(0, dtype=np.int64)
    if ctx["wall_patch"]:
        patch = read_boundary(case_dir)[ctx["wall_patch"]]
        wall_cells = np.asarray(owner[patch.start_face:patch.start_face + patch.n_faces])
    fields = {
        "collision_model_id": _read(t, "uniGasCollisionModelId", n),
        "particles": np.where(rho > 0, _read(t, f"uniGasRhoNMean_{f}", n), 0.0),
        "mfp": _read(t, f"variableHardSphereMeanFreePath_{f}", n),
        "extents": extents,
        "sub_cell_levels": _read(t, "uniGasSubCellLevels", n),
        "time_step_mct_ratio": _read(t, f"timeStepMCTRatio_{f}", n),
        "kn_gll": _read(t, "KnGLL", n, required=False),
        "number_density": rho,
        "rel_grad": relative_gradients(centres, owner, neighbour, rho_n=rho,
                                       temperature=temperature, velocity=velocity,
                                       molecular_mass_kg=cfg.gas.molecular_mass_kg),
    }
    result = assess_arrays(
        fields, n0=exitstate.from_config(cfg).number_density_per_m3,
        limits=_limits(cfg, settings),
        regions=region_masks(centres, standoff_m=ctx["standoff_m"], wall_cells=wall_cells))
    report = {"case": ctx["label"] or case_dir.resolve().name, "time": time,
              "standoff_m": ctx["standoff_m"],
              "limits": result["limits"], "regions": result["regions"]}
    path = case_dir / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# GENERATED by plumetools.plateugf.resolution -- mesh/time-step "
                    "resolution by cell type and region.\n"
                    + yaml.safe_dump(report, sort_keys=False), encoding="utf-8", newline="\n")
    volumes = _read(t, "V", n)
    figures = draw_maps(centres, volumes, result["_cells"], case_dir / "results",
                        label=f"{report['case']}, t = {time} s", plate=ctx["plate"])
    result.update(report, path=path, figures=figures)
    return result


def _print_summary(result: dict) -> None:
    def g(stats, key):
        value = (stats or {}).get(key)
        return "-" if value is None else f"{value:.3g}"
    for name, r in result["regions"].items():
        d, u = r["dsmc"], r["usp"]
        print(f"  {name:11s} cells {r['cells']:7d} (dsmc {d['cells']}, usp {u['cells']}, "
              f"excluded {r['excluded']}) | dsmc spacing/mfp p95 "
              f"{g(d['effective_spacing_over_mfp'], 'p95')} max {g(d['effective_spacing_over_mfp'], 'max')}"
              f", dt/tau max {g(d['time_step_mct_ratio'], 'max')} | usp G p95 "
              f"{g(u['gradient_number'], 'p95')} max {g(u['gradient_number'], 'max')}"
              f", split flagged {u['split_flagged']}")


def main(argv=None) -> int:
    """``python -m plumetools.plateugf resolution check <case_dir> [--time T]``
    or ``... resolution family <cases_dir> --output <dir>``."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(prog="python -m plumetools.plateugf resolution")
    steps = parser.add_subparsers(dest="step", required=True)
    check = steps.add_parser("check")
    check.add_argument("case_dir", type=Path)
    check.add_argument("--time")
    family = steps.add_parser("family")
    family.add_argument("cases_dir", type=Path)
    family.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "family":
        from plumetools.plateugf.resolutionfamily import run
        try:
            written = run(args.cases_dir, args.output)
        except (OSError, ValueError, KeyError) as exc:
            print(f"resolution family: {exc}", file=sys.stderr)
            return 2
        for path in written:
            print(f"    wrote {path}")
        return 0
    try:
        result = check_case(args.case_dir, args.time)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"resolution: {args.case_dir}: {exc}", file=sys.stderr)
        return 2
    print(f"{result['case']} t = {result['time']}: wrote {result['path']} "
          f"and {len(result['figures'])} maps")
    _print_summary(result)
    return 0


# --------------------------------------------------------------------------- #
# slice maps
# --------------------------------------------------------------------------- #

#: (title, unit, range, log, colour map), as :data:`plumetools.plateugf.viz.FIELDS`.
RESOLUTION_FIELDS = {
    "model": ("cell type (0 = USP, 1 = DSMC)", "uniGasCollisionModelId", (0.0, 1.0), False, "coolwarm"),
    "spacing": ("DSMC effective collision spacing / mean free path", "spacing / mfp",
                (1.0e-2, 10.0), True, "magma"),
    "gradient": ("USP cell gradient number G", "G", (1.0e-3, 10.0), True, "magma"),
    "split": ("USP cells with unsmoothed sampled Kn_GLL > breakdown_max", "flagged (1)", (0.0, 1.0), False,
              "Reds"),
}
RESOLUTION_KEYS = {"model": "model", "spacing": "spacing", "gradient": "gradient", "split": "split"}


def draw_maps(centres, volumes, cells: dict, out_dir: Path, *, label: str, plate) -> list[Path]:
    """``results/resolution-<field>-<plane>.png`` from :func:`assess_arrays`' ``_cells``."""
    from plumetools.plateugf.viz import draw
    model = np.asarray(cells["collision_model_id"], dtype=float)
    data = {"C": np.asarray(centres, dtype=float).reshape(-1, 3),
            "V": np.asarray(volumes, dtype=float).reshape(-1),
            "model": model,
            "spacing": cells["effective_spacing_over_mfp"],
            "gradient": cells["gradient_number"],
            "split": np.where(model == 0.0, np.asarray(cells["split_flagged"], dtype=float), np.nan)}
    return draw(data, out_dir, label=label, plate=plate or (0.0, 0.0, 0.0, 0.0),
                fields=RESOLUTION_FIELDS, keys=RESOLUTION_KEYS, prefix="resolution")
