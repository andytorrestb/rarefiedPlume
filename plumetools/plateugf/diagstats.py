r"""Startup and steady-mean statistics of the per-step load histories.

The solver writes one row per step with its Δt (``history.dat``); everything time
related is done here, Δt-weighted, so a variable time step is exact:

* :func:`time_bin` -- fixed physical-time bins; a step belongs to the bin that
  contains its END time (as the solver's block sums do).
* :func:`mser5` -- the MSER-5 truncation point of a series (White 1997): the
  start that minimises the squared standard error of the remaining mean,
  searched over the first half only. A minimum at the end of that range means
  the series has not settled.
* :func:`batch_means` -- the steady mean and its standard error from
  non-overlapping, equal-time batches after the settling time.
* :func:`steady` -- all of it for one load: settling time, mean, standard error,
  the sensitivity of the standard error to the batch length (its growth at x2
  and x4), and flags when the sampling is insufficient.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: Fewer post-settling batches than this: the standard error is not reported.
MIN_BATCHES = 10
#: Largest acceptable GROWTH of the standard error when the batch length is x2 or x4
#: (correlated batches make it grow), beyond the ratio's own sampling noise: the
#: flag is raised above ``MAX_SENSITIVITY + 2 sqrt(1 / (2 (n_k - 1)))``.
MAX_SENSITIVITY = 0.25
#: Equal-time bins the settling search runs on.
SETTLE_BINS = 500
#: Each batch must hold at least this many steps (as each block: README).
MIN_STEPS_PER_BATCH = 20
FLAGS = ("no_settle", "few_batches", "batch_sensitivity")


def time_bin(t, dt, y, width: float) -> pd.DataFrame:
    """Δt-weighted means of ``y`` in bins [k w, (k+1) w) by step end time
    (a step ending exactly on k w belongs to the bin ending there)."""
    t, dt, y = (np.asarray(a, float) for a in (t, dt, y))
    k = np.ceil(t / width - 1e-9).astype(np.int64) - 1
    frame = pd.DataFrame({"k": k, "w": dt, "wy": dt * y})
    g = frame.groupby("k", sort=True).sum()
    return pd.DataFrame({"t_start": g.index * width, "t_end": (g.index + 1) * width,
                         "sum_dt": g["w"].to_numpy(), "mean": (g["wy"] / g["w"]).to_numpy()})


def mser5(values) -> int:
    """MSER-5 truncation index into ``values`` (a multiple of 5)."""
    v = np.asarray(values, float)
    nb = v.size // 5
    if nb < 4:
        return 0
    z = v[: nb * 5].reshape(nb, 5).mean(axis=1)
    best, best_d = math.inf, 0
    for d in range(0, nb // 2 + 1):
        tail = z[d:]
        stat = ((tail - tail.mean()) ** 2).sum() / (tail.size ** 2)
        if stat < best:
            best, best_d = stat, d
    return 5 * best_d


def batch_means(t, dt, y, t0: float, n_batches: int) -> dict:
    """Mean and standard error over rows with t > t0, from ``n_batches`` equal-time
    batches (Δt-weighted batch means; empty batches are dropped)."""
    t, dt, y = (np.asarray(a, float) for a in (t, dt, y))
    keep = t > t0
    t, dt, y = t[keep], dt[keep], y[keep]
    if t.size == 0:
        return {"mean": math.nan, "sem": math.nan, "n": 0, "batch_len": math.nan}
    mean = float((dt * y).sum() / dt.sum())
    t_end = float(t.max())
    length = (t_end - t0) / n_batches
    idx = np.minimum(((t - t0) / length - 1e-9).astype(np.int64), n_batches - 1)
    sums = np.bincount(idx, weights=dt * y, minlength=n_batches)
    weights = np.bincount(idx, weights=dt, minlength=n_batches)
    counts = np.bincount(idx, minlength=n_batches)
    full = counts >= MIN_STEPS_PER_BATCH
    means = sums[full] / weights[full]
    n = int(full.sum())
    sem = float(means.std(ddof=1) / math.sqrt(n)) if n >= 2 else math.nan
    return {"mean": mean, "sem": sem, "n": n, "batch_len": length}


def steady(t, dt, y, *, t_min_settle: float | None = None, base_batches: int = 20) -> dict:
    """Settling time, steady mean, standard error, batch-length sensitivity and flags."""
    t, dt, y = (np.asarray(a, float) for a in (t, dt, y))
    flags = []
    t_first = float(t[0] - dt[0])
    width = (float(t[-1]) - t_first) / min(SETTLE_BINS, t.size)
    bins = time_bin(t - t_first, dt, y, width)
    d = mser5(bins["mean"].to_numpy())
    if d >= 5 * ((len(bins) // 5) // 2):
        flags.append("no_settle")
    settle_t = t_first + float(bins["t_start"].iloc[d]) if len(bins) else t_first
    if t_min_settle is not None:
        settle_t = max(settle_t, float(t_min_settle))
    steps_after = int((t > settle_t).sum())
    n_batches = min(base_batches, steps_after // MIN_STEPS_PER_BATCH)
    result = {"settle_t": settle_t, "n_steps": steps_after}
    if n_batches < MIN_BATCHES:
        flags.append("few_batches")
        b = batch_means(t, dt, y, settle_t, max(n_batches, 1))
        result.update(mean=b["mean"], sem=math.nan, n_batches=b["n"], batch_len=b["batch_len"],
                      sensitivity=math.nan)
    else:
        b = batch_means(t, dt, y, settle_t, n_batches)
        sensitivity, flagged = 0.0, False
        for k in (2, 4):
            longer = batch_means(t, dt, y, settle_t, max(n_batches // k, 2))
            if not (b["sem"] > 0 and longer["n"] >= 2):
                continue
            growth = longer["sem"] / b["sem"] - 1.0
            sensitivity = max(sensitivity, growth)
            flagged |= growth > MAX_SENSITIVITY + 2.0 * math.sqrt(1.0 / (2.0 * (longer["n"] - 1)))
        if flagged:
            flags.append("batch_sensitivity")
        result.update(mean=b["mean"], sem=b["sem"], n_batches=b["n"], batch_len=b["batch_len"],
                      sensitivity=float(sensitivity))
    result["flags"] = [f for f in FLAGS if f in flags]
    return result
