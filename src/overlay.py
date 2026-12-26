"""Early-warning triggers and a mechanical reserve overlay for a frozen model.

Every signal at quarter q uses only what was known by q. Rules, fixed before the first run:

trigger              fires when
defaults             actual / predicted defaults of the live book above 1.25 in two quarters running
macro_drift          PSI of the 4-quarter change in house prices or unemployment above 0.25
outside_range        more than 1% of balance has a mark-to-market LTV above the training 99.9th percentile
severity             loss per liquidated loan, last 4 quarters, more than 25% away from the model
liquidation          share of defaults liquidated after 8-11 quarters more than 25% away from the model
forbearance          more than 10% of the last 4 quarters' defaults are in forbearance or disaster relief

Overlay multiplier = defaults ratio x severity ratio x liquidation ratio, each over the trailing window and
each used only if its own trigger has fired in the last 4 quarters, with the product held between 0.2 and 5.
If the forbearance trigger has fired, flagged defaults are left out of the defaults ratio.
macro_drift and outside_range warn but do not change the reserve: they carry no size.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src import lgd as L

BREACH, PSI_RED, RANGE_SHARE, TOL, FORB = 1.25, 0.25, 0.01, 0.25, 0.10
FLOOR, CAP = 0.2, 5.0
MIN_LIQ = 30  # fewer liquidations or aged defaults than this give no signal
TRIGGERS = ["defaults", "macro_drift", "outside_range", "severity", "liquidation", "forbearance"]


def flagged() -> pl.Expr:
    return (pl.col("assistance_plan") == "F").fill_null(False) | (pl.col("disaster_dlq") == "Y").fill_null(False)


def _design(d: pl.DataFrame):
    return L.lgd_design(d["ltv_default"].to_numpy(), *L.flags(d), d["upb"].to_numpy())


def lgd_signals(defaults: pl.DataFrame, model: L.LGDModel, q: int) -> dict:
    """Realised severity and liquidation rate against the frozen model, as known at q."""
    out = {"severity_ratio": None, "liquidation_ratio": None, "n_liquidated_4q": 0, "n_aged": 0}
    d = defaults.filter(pl.col("ltv_default").is_not_null())
    liq = d.filter(pl.col("liquidated") & ~pl.col("loss_undisclosed"), pl.col("exit_q").is_between(q - 3, q))
    out["n_liquidated_4q"] = liq.height
    if liq.height >= MIN_LIQ:
        u = liq["upb"].to_numpy()
        out["severity_ratio"] = float(liq["actual_loss"].sum() / (model.parts(_design(liq))[1] * u).sum())
    aged = d.filter(pl.col("outcome_q").is_between(q - 11, q - 8))
    out["n_aged"] = aged.height
    if aged.height >= MIN_LIQ:
        gone = (aged["liquidated"] & (aged["exit_q"] <= q).fill_null(False)).to_numpy()
        out["liquidation_ratio"] = float(gone.mean() / model.parts(_design(aged))[0].mean())
    return out


def forbearance_share(defaults: pl.DataFrame, q: int) -> float:
    d = defaults.filter(pl.col("outcome_q").is_between(q - 3, q))
    return float(d.select(flagged().mean()).item() or 0.0)


def add_triggers(sig: pl.DataFrame) -> pl.DataFrame:
    """`sig`: one row per quarter, sorted, starting with the freeze quarter (which has no outcome yet)."""
    away = lambda c: ((pl.col(c) - 1).abs() > TOL).fill_null(False)
    breach = (pl.col("actual") / pl.col("predicted") > BREACH).fill_null(False)
    return sig.with_columns(
        t_defaults=breach & breach.shift(1).fill_null(False),
        t_macro_drift=pl.max_horizontal("psi_hpi", "psi_unemp") > PSI_RED,
        t_outside_range=pl.col("share_outside") > RANGE_SHARE,
        t_severity=away("severity_ratio"), t_liquidation=away("liquidation_ratio"),
        t_forbearance=pl.col("forbearance_share") > FORB)


def multiplier(sig: pl.DataFrame, i: int) -> dict:
    """Overlay at row i of `add_triggers` output, from rows up to i only."""
    w = sig[max(0, i - 3): i + 1]
    on = {t: bool(w[f"t_{t}"].any()) for t in TRIGGERS}
    m = {"m_defaults": 1.0, "m_severity": 1.0, "m_liquidation": 1.0}
    pred = w["predicted"].sum()
    if on["defaults"] and pred:
        act = w["actual"].sum() - (w["actual_flagged"].sum() if on["forbearance"] else 0)
        m["m_defaults"] = act / pred
    for k in ("severity", "liquidation"):
        last = w[f"{k}_ratio"].drop_nulls()
        if on[k] and len(last):
            m[f"m_{k}"] = last[-1]
    return {**m, "multiplier": float(np.clip(np.prod(list(m.values())), FLOOR, CAP))}
