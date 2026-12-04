r"""The ``uniGasPlateDiagnostics`` entry of ``system/fieldPropertiesDict``.

Enabling the in-run sampling is this one entry: it is appended after the two
``uniGasVolFields`` entries (which are left byte-identical), and needs the
diagnostics uniGasFoam build (``cases/plate-diagnostics/runBuild.sh``). Its
settings come from ``case.yaml``'s ``plate_diagnostics`` section, which the
study's generator fills (:mod:`plumetools.plateugf.generation`):

    wall_patch                 plate patch name, or null in a free-plume twin
    backflow_patch             patch whose deleted mass is the nozzle backflow
    origin_m                   sphere centre (the nozzle centre)
    sphere_radii_m             sampling hemispheres [m]
    n_theta_bins, theta_max_deg
    planes                     [{x_m, half_y_m, half_z_m}]: virtual plate rectangles
    bands_y, bands_z           [min, max, n] of face-centre |y| / |z| [m]
    n_cos_bins                 incidence-angle bins (cos theta)
    block_interval_s           null: the sampling leg / 100 (see README)
    flush_rows, surface_clearance_fraction

Spec: docs/superpowers/specs/2026-12-04-plate-diagnostics-design.md §4.3.
"""
from __future__ import annotations

import math

from plumetools.nozzleplume.constants import BOLTZMANN_J_PER_K

SECTION = "plate_diagnostics"
#: Default blocks per sampling leg.
BLOCKS_PER_LEG = 100


def _g(value) -> str:
    return f"{float(value):.10g}"


def exit_speed(cfg_raw: dict) -> float:
    """U0 = S0 sqrt(2 k T0 / m) [m/s]."""
    t0 = float(cfg_raw["exit"]["temperature_K"])
    m = float(cfg_raw["gas"]["molecular_mass_kg"])
    return float(cfg_raw["exit"]["speed_ratio"]) * math.sqrt(2.0 * BOLTZMANN_J_PER_K * t0 / m)


def default_block_interval(cfg_raw: dict, sampling_leg_s: float | None = None) -> float:
    """The sampling leg / ``BLOCKS_PER_LEG``; the leg defaults to
    ``dsmc.sampling_domain_transits`` x ``domain.x_max_m`` / U0."""
    if sampling_leg_s is None:
        sampling_leg_s = (float(cfg_raw["dsmc"]["sampling_domain_transits"])
                          * float(cfg_raw["domain"]["x_max_m"]) / exit_speed(cfg_raw))
    return float(sampling_leg_s) / BLOCKS_PER_LEG


def render_entry(cfg_raw: dict, sampling_leg_s: float | None = None) -> str:
    """The ``field { fieldModel uniGasPlateDiagnostics; ... }`` block, indented for
    the ``uniGasFields ( ... )`` list."""
    d = cfg_raw[SECTION]
    species = str(cfg_raw["gas"]["species_name"])
    interval = d.get("block_interval_s")
    if interval is None:
        interval = default_block_interval(cfg_raw, sampling_leg_s)
    vec = lambda v: "(" + " ".join(_g(x) for x in v) + ")"  # noqa: E731
    band = lambda b: f"({_g(b[0])} {_g(b[1])} {int(b[2])})"  # noqa: E731
    planes = " ".join(f"{{ x {_g(p['x_m'])}; halfY {_g(p['half_y_m'])}; halfZ {_g(p['half_z_m'])}; }}"
                      for p in d.get("planes") or [])
    props = [f"typeIds ({species});"]
    if d.get("wall_patch"):
        props.append(f"wallPatch {d['wall_patch']};")
    props += [
        f"backflowPatch {d['backflow_patch']};",
        f"origin {vec(d['origin_m'])};",
        f"sphereRadii {vec(d['sphere_radii_m'])};",
        f"nThetaBins {int(d['n_theta_bins'])};",
        f"thetaMaxDeg {_g(d['theta_max_deg'])};",
        f"planes ( {planes} );" if planes else "planes ( );",
        f"bandsY {band(d['bands_y'])};",
        f"bandsZ {band(d['bands_z'])};",
        f"nCosBins {int(d['n_cos_bins'])};",
        f"blockInterval {float(interval):.6g};",
        f"flushRows {int(d['flush_rows'])};",
        f"surfaceClearanceFraction {_g(d['surface_clearance_fraction'])};",
    ]
    return "\n".join([
        "    // In-run sampling for the plate-load diagnostics: one reduced row per step",
        "    // (postProcessing/plateDiagnostics/<startTime>/history.dat) and block sums",
        "    // (blocks.dat). Passive: changes no particle and no other field.",
        "    field",
        "    {",
        "        fieldModel              uniGasPlateDiagnostics;",
        "        timeProperties",
        "        {",
        "            sampleInterval              1;",
        "            resetAtOutput               off;",
        "        }",
        "        uniGasPlateDiagnosticsProperties",
        "        {",
        *[f"            {p}" for p in props],
        "        }",
        "    }",
        "",
    ])


def append_entry(field_properties: str, cfg_raw: dict, sampling_leg_s: float | None = None) -> str:
    """``field_properties`` with the entry added as the last element of the
    ``uniGasFields`` list; everything else is unchanged."""
    head, sep, tail = field_properties.rpartition("\n);")
    if not sep:
        raise ValueError("fieldPropertiesDict has no closing ');' for uniGasFields")
    return head + "\n" + render_entry(cfg_raw, sampling_leg_s) + sep + tail
