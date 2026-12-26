"""Discrimination, calibration and stability metrics."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import beta, rankdata


def auc(y, p) -> float:
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(y, p) -> float:
    y, p = np.asarray(y, bool), np.asarray(p)
    grid = np.unique(p)
    cdf = lambda v: np.searchsorted(np.sort(v), grid, side="right") / len(v)
    return float(np.abs(cdf(p[y]) - cdf(p[~y])).max())


def discrimination(y, p) -> dict:
    a = auc(y, p)
    return {"n": len(y), "n_defaults": int(np.sum(y)), "auc": a, "gini": 2 * a - 1, "ks": ks(y, p),
            "brier": float(np.mean((np.asarray(p, float) - y) ** 2)),
            "predicted_rate": float(np.mean(p, dtype=float)), "actual_rate": float(np.mean(y))}


def jeffreys_pvalue(n, d, pd_est) -> float:
    """P(true PD <= estimate | data) under a Jeffreys prior. Small values mean
    the model underestimates risk. Assumes independent defaults, so with
    correlated defaults it rejects too often."""
    return float(beta.cdf(pd_est, d + 0.5, n - d + 0.5))


def light(p: float) -> str:
    return "GREEN" if p >= 0.05 else "AMBER" if p >= 0.01 else "RED"


def calibration_table(y, p, bins: int = 10) -> pl.DataFrame:
    order = np.argsort(p, kind="stable")
    rows = []
    for g, idx in enumerate(np.array_split(order, bins), 1):
        n, d, m = len(idx), int(np.sum(np.asarray(y)[idx])), float(np.mean(np.asarray(p)[idx], dtype=float))
        pv = jeffreys_pvalue(n, d, m)
        rows.append({"grade": g, "n": n, "n_defaults": d, "predicted": m, "actual": d / n,
                     "jeffreys_p": pv, "light": light(pv)})
    return pl.DataFrame(rows)


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index on the expected sample's deciles."""
    e, a = (np.asarray(v, float) for v in (expected, actual))
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    cuts = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    share = lambda v: np.maximum(np.bincount(np.searchsorted(cuts, v, side="left"), minlength=len(cuts) + 1) / len(v), 1e-6)
    pe, pa = share(e), share(a)
    return float(((pa - pe) * np.log(pa / pe)).sum())


def psi_light(v: float) -> str:
    return "GREEN" if v < 0.10 else "AMBER" if v < 0.25 else "RED"
