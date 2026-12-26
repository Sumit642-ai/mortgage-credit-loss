"""CECL and IFRS 9 reserves for the book at a given date.

Every assumption below was fixed before any reserve was calculated.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import polars as pl

from src import lgd as L
from src.ecl import MacroPath, project
from src.ead import scheduled_balance
from src.load import quarter_of
from src.panel import add_macro
from src.pd_model import fit_pd

LIFE_Q = 120        # 30 years
SUPPORTABLE_Q = 8   # reasonable-and-supportable forecast
REVERSION_Q = 4     # straight-line return to long-run averages
WEIGHTS = {"base": 0.6, "upside": 0.2, "downside": 0.2}
DOWN_HPI, DOWN_UNEMP = -0.20, 4.0  # reached evenly over the supportable period
SICR_RATIO = 2.5    # 12-month PD now / 12-month PD expected at origination
CHUNK = 40_000


def get_models(root: Path, asof_q: int, exclude: tuple[int, int] | None = None):
    """Fit (or load) PD and LGD models frozen at `asof_q`. `exclude` drops
    outcomes in a range of quarters, e.g. the forbearance period."""
    proc = root / "data" / "processed"
    src = [proc / "defaults.parquet", *(proc / "panel").glob("*.parquet"),
           *(root / "src" / f for f in ("pd_model.py", "lgd.py", "panel.py"))]
    f = proc / f"models_{asof_q}{'' if exclude is None else f'_ex{exclude[0]}_{exclude[1]}'}.pkl"
    if f.exists() and f.stat().st_mtime > max(p.stat().st_mtime for p in src):
        return pickle.loads(f.read_bytes())
    keep = None if exclude is None else ~pl.col("outcome_q").is_between(*exclude)
    panel = pl.scan_parquet(proc / "panel" / "panel_*.parquet")
    d = pl.read_parquet(proc / "defaults.parquet")
    out = fit_pd(panel, asof_q, extra=keep)[0], L.fit_lgd(d if keep is None else d.filter(keep), asof_q)
    f.write_bytes(pickle.dumps(out))
    return out


def long_run(macro: pl.DataFrame, asof_q: int) -> tuple[np.ndarray, np.ndarray]:
    """Each state's mean quarterly log HPI growth and mean unemployment to date."""
    h = macro.filter(pl.col("q") <= asof_q).sort("state", "q")
    hp = h.filter(pl.col("hpi").is_not_null()).group_by("state").agg(
        g=(pl.col("hpi").last() / pl.col("hpi").first()).log() / (pl.col("q").last() - pl.col("q").first())).sort("state")
    un = h.group_by("state").agg(pl.col("unemp").mean()).sort("state")
    return hp["g"].to_numpy(), un["unemp"].to_numpy()


def extend(path: MacroPath, macro: pl.DataFrame, n_q: int = LIFE_Q) -> MacroPath:
    """Append straight-line reversion to long-run averages, then hold them."""
    g_bar, u_bar = long_run(macro, path.asof_q)
    m = n_q + 5 - path.hpi.shape[1]
    w = np.minimum(np.arange(1, m + 1) / REVERSION_Q, 1.0)
    g0 = np.log(path.hpi[:, -1] / path.hpi[:, -2])
    g = g0[:, None] * (1 - w) + g_bar[:, None] * w
    u = path.unemp[:, [-1]] * (1 - w) + u_bar[:, None] * w
    return MacroPath(path.states, path.asof_q, np.hstack([path.hpi, path.hpi[:, [-1]] * np.exp(g.cumsum(1))]),
                     np.hstack([path.unemp, u]), np.r_[path.mortgage, np.full(m, path.mortgage[-1])])


def scenario(flat: MacroPath, trend: MacroPath, name: str) -> MacroPath:
    if name == "base":
        return flat
    if name == "upside":
        return trend
    ramp = np.r_[np.zeros(5), np.arange(1, flat.hpi.shape[1] - 4) / SUPPORTABLE_Q]
    return shifted(flat, DOWN_HPI * ramp, DOWN_UNEMP * ramp)


def shifted(p: MacroPath, hpi_pct, unemp_pts) -> MacroPath:
    return MacroPath(p.states, p.asof_q, p.hpi * (1 + hpi_pct), p.unemp + unemp_pts, p.mortgage)


def lifetime(model, lgd, book: pl.DataFrame, path: MacroPath, n_q: int = LIFE_Q):
    """Per-loan totals and the book's quarterly loss and default curves."""
    parts, loss_q, pd_q = [], np.zeros(n_q), np.zeros(n_q)
    disc = np.arange(1, n_q + 1) / 4
    for i in range(0, book.height, CHUNK):
        b = book.slice(i, CHUNK)
        p = project(model, lgd, b, path, n_q)
        pv = p.loss * (1 + b["rate"].to_numpy()[:, None] / 100) ** -disc
        parts.append(np.column_stack([p.loss.sum(1), pv.sum(1), pv[:, :4].sum(1), p.pd.sum(1), p.pd[:, :4].sum(1)]))
        loss_q += p.loss.sum(0)
        pd_q += p.pd.sum(0)
    cols = ["loss", "pv", "pv_12m", "pd_life", "pd_12m"]
    return pl.DataFrame(np.vstack(parts), schema=cols), loss_q, pd_q


def origination_pd(model, lgd, book: pl.DataFrame, trend: MacroPath) -> np.ndarray:
    """12-month PD the lender would have expected, at origination, for a loan
    of this age: up to date, prices as at origination, market-rate note."""
    paid = (book["orig_term"].fill_null(360) - book["remaining_months"].fill_null(360)).clip(0, None).to_numpy()
    bal = scheduled_balance(book["orig_upb"].to_numpy(), book["rate"].to_numpy(), book["orig_term"].fill_null(360).to_numpy(), paid)
    b = book.with_columns(mtm_ltv=pl.Series(100 * np.maximum(bal, 1) / book["orig_value"].to_numpy()),
                          dlq=pl.lit(0, pl.Int32))
    level = np.repeat(trend.hpi[:, [4]], 9, axis=1)
    calm = MacroPath(trend.states, trend.asof_q, level, np.zeros_like(level), np.zeros(9))
    return np.concatenate([
        project(model, lgd, b.slice(i, CHUNK), calm, 4, incentive=np.zeros(b.slice(i, CHUNK).height)).pd.sum(1)
        for i in range(0, b.height, CHUNK)])


def defaulted_book(root: Path, asof_q: int) -> pl.DataFrame:
    """Loans that defaulted on or before the as-of date and are still open.
    The PD models never see these; they are IFRS 9 stage 3, or stage 2 if cured."""
    proc = root / "data" / "processed"
    d = pl.scan_parquet(proc / "defaults.parquet").filter(pl.col("outcome_q") <= asof_q).select("loan_id")
    month = asof_q // 4 * 100 + (asof_q % 4 + 1) * 3
    now = (pl.scan_parquet(proc / "loans" / "perf_*.parquet")
           .filter(pl.col("period") == month, pl.col("zb_code").is_null())
           .select("loan_id", "upb", "dlq", "is_reo", "rate", q=quarter_of(pl.col("period")))
           .join(d, on="loan_id", how="semi"))
    orig = pl.scan_parquet(proc / "loans" / "orig_*.parquet").select(
        "loan_id", "state", "orig_q", "mi_pct", "occupancy", orig_value=pl.col("orig_upb") / (pl.col("ltv") / 100))
    macro = pl.scan_parquet(proc / "macro.parquet").drop("national_fallback")
    return (add_macro(now.join(orig, on="loan_id"), macro).filter(pl.col("mtm_ltv").is_not_null())
            .with_columns(stage3=(pl.col("dlq") >= 3).fill_null(True) | pl.col("is_reo")).collect(engine="streaming"))
