"""Loss given default = P(liquidation | default) x severity | liquidation.

Many loans that reach 90 days past due cure or pay off with no loss, so
severity on liquidated loans alone would overstate LGD.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.load import quarter_of
from src.pd_model import _pieces, fit_mnlogit, softmax
from src.panel import CREDIT_CODES

# States where foreclosure normally goes through the courts (slower, costlier).
# Conventional grouping; some states allow both routes.
JUDICIAL = ["CT", "DE", "FL", "HI", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "NJ", "NM",
            "NY", "ND", "OH", "PA", "SC", "VT", "WI"]
WORKOUT_Q = 8  # defaults need this long to resolve before they train the model
SEV_SCALE = 2.0  # severity modelled on 0-200% of balance
NAMES = ["const", "ltv_lt60", "ltv_60_80", "ltv_gt80", "judicial", "has_mi", "investor", "log_upb"]
N_FEATURES = len(NAMES)  # lgd_design adds one more column, MI cover, for StructuralLGD


def build_defaults(panel: pl.LazyFrame, perf: pl.LazyFrame, macro: pl.LazyFrame) -> pl.DataFrame:
    """One row per first default, with how it ended (as far as is observed)."""
    exits = perf.filter(pl.col("zb_code").is_not_null()).select(
        "loan_id", "zb_code", "actual_loss", "net_sale_proceeds", "expenses", "delinquent_interest",
        "mi_recoveries", "non_mi_recoveries", exit_q=quarter_of(pl.col("period")),
        has_defect=pl.col("defect_date").is_not_null(),
    ).unique("loan_id", keep="last")
    hpi = macro.select("state", outcome_q="q", hpi_default="hpi")
    return (
        panel.filter(pl.col("outcome") == "default")
        .select("loan_id", "q", "outcome_q", "state", "upb", "mtm_ltv", "hpi", "mi_pct",
                "occupancy", "orig_q", "fico", "assistance_plan", "disaster_dlq")
        .join(hpi, on=["state", "outcome_q"], how="left")
        .join(exits, on="loan_id", how="left")
        .with_columns(
            ltv_default=pl.col("mtm_ltv") * pl.col("hpi") / pl.col("hpi_default"),
            liquidated=pl.col("zb_code").is_in(CREDIT_CODES).fill_null(False),
        )
        # Liquidated but loss not disclosed (defect settlement, or too recent).
        .with_columns(loss_undisclosed=pl.col("liquidated") & pl.col("actual_loss").is_null())
        .collect(engine="streaming").sort("loan_id")
    )


def lgd_design(ltv, judicial, has_mi, investor, mi_cover, upb) -> np.ndarray:
    n = len(upb)
    return np.column_stack([
        np.ones(n), *[p / 10 for p in _pieces(np.asarray(ltv, float), [60, 80], 10, 150)],
        judicial, has_mi, investor, np.log(np.maximum(upb, 1000) / 1e5), mi_cover])


def flags(df: pl.DataFrame):
    return ((df["state"].is_in(JUDICIAL)).to_numpy().astype(float),
            (df["mi_pct"].fill_null(0) > 0).to_numpy().astype(float),
            (df["occupancy"] == "I").fill_null(False).to_numpy().astype(float),
            df["mi_pct"].fill_null(0).to_numpy() / 100)


def fit_fractional(X, y, ridge=1e-3):
    """Fractional logit (quasi-likelihood) for y in [0, 1]."""
    b = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen), X.T @ (y - p) - pen * b)
        b += step
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("fractional logit did not converge")


@dataclass
class LGDModel:
    b_liq: np.ndarray
    b_sev: np.ndarray
    n_defaults: int
    n_liquidated: int
    mean_lgd: float  # dollar-weighted, on the training defaults

    def parts(self, X):
        X = X[:, :N_FEATURES]
        s = lambda b: 1 / (1 + np.exp(-X @ b))
        return s(self.b_liq), SEV_SCALE * s(self.b_sev)

    def predict(self, X) -> np.ndarray:
        p, s = self.parts(X)
        return p * s


def lgd_training(defaults: pl.DataFrame, asof_q: int) -> pl.DataFrame:
    """Defaults at least WORKOUT_Q old at `asof_q`, with only the outcomes
    known by then: a liquidation after `asof_q` counts as not liquidated."""
    known = (pl.col("exit_q") <= asof_q).fill_null(False)
    return (
        defaults.filter(pl.col("outcome_q") <= asof_q - WORKOUT_Q, pl.col("ltv_default").is_not_null(),
                        ~(pl.col("loss_undisclosed") & known))
        .with_columns(liq=pl.col("liquidated") & known)
        .with_columns(loss=pl.when(pl.col("liq")).then(pl.col("actual_loss")).otherwise(0.0))
        .drop("liquidated", "actual_loss", "zb_code", "exit_q", "loss_undisclosed", "has_defect")
    )


def fit_lgd(defaults: pl.DataFrame, asof_q: int) -> LGDModel:
    df = lgd_training(defaults, asof_q)
    X = lgd_design(df["ltv_default"].to_numpy(), *flags(df), df["upb"].to_numpy())[:, :N_FEATURES]
    liq = df["liq"].to_numpy()
    sev = np.clip((df["loss"] / df["upb"]).to_numpy()[liq], 0, SEV_SCALE) / SEV_SCALE
    return LGDModel(fit_fractional(X, liq.astype(float)), fit_fractional(X[liq], sev),
                    len(df), int(liq.sum()), float(df["loss"].sum() / df["upb"].sum()))


@dataclass
class StructuralLGD:
    """Challenger: severity from its accounting identity instead of a curve.

    severity = 1 + costs - proceeds_ratio / LTV - mi_ratio * MI cover, floored at 0

    `proceeds_ratio` is net sale proceeds over index-implied home value. The
    three ratios are estimated on liquidations known at the as-of date; the
    probability of liquidation is the champion's.
    """
    champion: LGDModel
    cost_ratio: float
    proceeds_ratio: float
    mi_ratio: float

    def parts(self, X):
        p, _ = self.champion.parts(X)
        ltv = (10 + 10 * X[:, 1:4].sum(1)) / 100
        s = 1 + self.cost_ratio - self.proceeds_ratio / ltv - self.mi_ratio * X[:, N_FEATURES]
        return p, np.maximum(s, 0)

    def predict(self, X) -> np.ndarray:
        p, s = self.parts(X)
        return p * s


def fit_structural(defaults: pl.DataFrame, asof_q: int, champion: LGDModel) -> StructuralLGD:
    d = lgd_training(defaults, asof_q).filter("liq")
    tot = lambda e: float(d.select(e.sum()).item())
    z = lambda c: pl.col(c).fill_null(0)
    upb = pl.col("upb")
    return StructuralLGD(
        champion,
        cost_ratio=tot(z("expenses") + z("delinquent_interest") + z("non_mi_recoveries")) / tot(upb),
        proceeds_ratio=-tot(z("net_sale_proceeds")) / tot(100 * upb / pl.col("ltv_default")),
        mi_ratio=-tot(z("mi_recoveries")) / tot(upb * z("mi_pct") / 100),
    )
