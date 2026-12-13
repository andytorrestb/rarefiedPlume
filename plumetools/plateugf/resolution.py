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
  cell above ``breakdown_max`` is flagged.

Gradients use the solver's stencil (``localKnudsen.C``): per cell, the largest
``|dQ| / |dc|`` over its face neighbours. A pair is skipped unless both cells
hold gas. Cells without gas, with a sentinel mean free path, or with an
unknown model id are excluded from every metric and counted.
"""
from __future__ import annotations

import math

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
    split = usp & (np.where(np.isfinite(max_rel), mfp * max_rel, 0.0) > limits["breakdown_max"])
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
