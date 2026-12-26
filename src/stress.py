"""Fed scenarios mapped from national to state paths."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.ecl import MacroPath
from src.macro import load_fed_scenario

HORIZON = 13  # 2026Q1-2029Q1


def state_betas(macro: pl.DataFrame, asof_q: int) -> pl.DataFrame:
    """Slope of each state's 4-quarter change on the national one, history to
    `asof_q`: log house prices, and unemployment in points."""
    h = macro.filter(pl.col("q") <= asof_q).sort("state", "q").with_columns(
        dh=pl.col("hpi").log().diff(4).over("state"), du=pl.col("unemp").diff(4).over("state"))
    us = h.filter(pl.col("state") == "US").select("q", dh_us="dh", du_us="du")
    slope = lambda y, x: pl.cov(y, x) / pl.col(x).var()
    return (h.join(us, on="q").drop_nulls(["dh", "du", "dh_us", "du_us"]).group_by("state")
            .agg(beta_hpi=slope("dh", "dh_us"), beta_unemp=slope("du", "du_us"), n=pl.len()).sort("state"))


def fed_path(raw_dir, macro: pl.DataFrame, asof_q: int, name: str) -> MacroPath:
    """State path = state's own jump-off level moved by beta x national change."""
    hist, scen = load_fed_scenario(raw_dir, "historic"), load_fed_scenario(raw_dir, name)
    if scen["q"][0] != asof_q + 1 or hist["q"][-1] != asof_q:
        raise ValueError("scenario must start the quarter after the as-of date")
    scen = scen.head(HORIZON)
    b = state_betas(macro, asof_q)
    past = macro.filter(pl.col("q").is_between(asof_q - 4, asof_q)).sort("state", "q")
    n = b.height
    grid = lambda c: past[c].to_numpy().reshape(n, 5).astype(float)
    hpi, un = grid("hpi"), grid("unemp")
    g = np.log(scen["hpi"].to_numpy() / hist["hpi"][-1])
    du = scen["unemp"].to_numpy() - hist["unemp"][-1]
    return MacroPath(
        b["state"].to_list(), asof_q,
        np.hstack([hpi, hpi[:, [-1]] * np.exp(b["beta_hpi"].to_numpy()[:, None] * g)]),
        np.hstack([un, np.maximum(un[:, [-1]] + b["beta_unemp"].to_numpy()[:, None] * du, 0.5)]),
        np.r_[grid("mortgage_rate")[0], scen["mortgage_rate"].to_numpy()])
