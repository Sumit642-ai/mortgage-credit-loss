"""Competing-risks quarterly hazard, as a transition model.

A live loan is current (0), 30 (1) or 60 (2) days past due. Each quarter it
moves to one of five outcomes: 0, 1, 2, default, prepay. Two multinomial logits
are fitted: one for current loans, one for delinquent loans. Delinquency has to
be a state, not a fixed input, or a multi-year projection would freeze each
loan at the status it had on the as-of date.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.panel import training_rows

DEFAULT, PREPAY = 3, 4
N_OUT = 5
OUTCOMES = ["current", "dpd30", "dpd60", "default", "prepay"]

RAW = ["loan_id", "q", "outcome", "outcome_q", "next_dlq", "dlq", "orig_q", "fico", "dti",
       "mtm_ltv", "rate_incentive", "unemp_chg_4q", "hpi_chg_4q", "occupancy",
       "purpose", "channel", "first_time_buyer", "n_borrowers", "mi_pct",
       "orig_term", "orig_upb", "harp"]
STATIC = ["fico_lt660", "fico_660_740", "fico_gt740", "fico_missing", "dti_10", "dti_missing",
          "investor", "second_home", "cashout", "rate_refi", "third_party", "first_time",
          "one_borrower", "has_mi", "short_term", "log_upb", "harp"]
DYNAMIC = ["ltv_lt60", "ltv_60_80", "ltv_gt80", "age_lt1y", "age_1_3y", "age_3_6y", "age_gt6y",
           "incent_neg", "incent_0_1", "incent_gt1", "unemp_chg", "hpi_chg"]
NAMES = ["const", *STATIC, *DYNAMIC, "is_dpd60"]


def _pieces(x: np.ndarray, knots: list[float], lo: float, hi: float) -> list[np.ndarray]:
    """Linear spline: one slope per segment, clipped to [lo, hi]."""
    edges = [lo, *knots, hi]
    return [np.clip(x, a, b) - a for a, b in zip(edges[:-1], edges[1:])]


def static_design(df: pl.DataFrame) -> np.ndarray:
    # 300 is the floor code and behaves like a missing score (see CLAUDE.md log).
    fico = df["fico"].to_numpy().astype(float)
    fico = np.where(fico <= 300, np.nan, fico)
    dti = df["dti"].to_numpy().astype(float)
    f = np.where(np.isnan(fico), 720.0, fico) / 100
    is_ = lambda c, *v: df[c].is_in(list(v)).fill_null(False).to_numpy().astype(float)
    cols = [
        *_pieces(f, [6.6, 7.4], 5.0, 8.5), np.isnan(fico).astype(float),
        np.where(np.isnan(dti), 35.0, dti) / 10, np.isnan(dti).astype(float),
        is_("occupancy", "I"), is_("occupancy", "S"),
        is_("purpose", "C"), is_("purpose", "N", "R"),
        is_("channel", "B", "C", "T"), is_("first_time_buyer", "Y"),
        is_("n_borrowers", 1), (df["mi_pct"].fill_null(0) > 0).to_numpy().astype(float),
        (df["orig_term"] <= 240).fill_null(False).to_numpy().astype(float),
        np.log(df["orig_upb"].to_numpy() / 1e5), is_("harp", "Y"),
    ]
    return np.column_stack(cols)


def dynamic_design(mtm_ltv, age_q, incentive, unemp_chg, hpi_chg) -> np.ndarray:
    age = np.clip(np.asarray(age_q, float), 0, 48) / 4
    inc = np.clip(incentive, -4, 4)
    return np.column_stack([
        *[p / 10 for p in _pieces(np.asarray(mtm_ltv, float), [60, 80], 10, 150)],
        *_pieces(age, [1, 3, 6], 0, 12),
        np.minimum(inc, 0), np.clip(inc, 0, 1), np.maximum(inc - 1, 0),
        unemp_chg, np.asarray(hpi_chg) * 10,
    ])


def assemble(static: np.ndarray, dynamic: np.ndarray, dpd60) -> np.ndarray:
    n = len(static)
    return np.column_stack([np.ones(n), static, dynamic, np.broadcast_to(dpd60, n)])


def design(df: pl.DataFrame) -> np.ndarray:
    d = dynamic_design(*(df[c].to_numpy() for c in ("mtm_ltv",)),
                       (df["q"] - df["orig_q"]).to_numpy(),
                       *(df[c].to_numpy() for c in ("rate_incentive", "unemp_chg_4q", "hpi_chg_4q")))
    return assemble(static_design(df), d, (df["dlq"] == 2).to_numpy().astype(float))


def softmax(eta: np.ndarray) -> np.ndarray:
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / e.sum(axis=1, keepdims=True)


def fit_mnlogit(X, y, n_out=N_OUT, offset=None, ridge=1e-3, tol=1e-8, max_iter=60):
    """Multinomial logit by Newton's method, outcome 0 as base.

    The tiny ridge only matters where a category has almost no events. Returns
    (beta, se), each (n_features, n_out), column 0 being zero.
    """
    n, k = X.shape
    J = n_out - 1
    Y = np.eye(n_out)[y][:, 1:]
    off = np.zeros(n_out) if offset is None else np.asarray(offset, float)
    pen = np.full(k, ridge)
    pen[0] = 0
    B = np.zeros((k, J))

    def loglik(B):
        eta = np.column_stack([np.zeros(n), X @ B]) + off
        m = eta.max(1)
        return eta[np.arange(n), y].sum() - (m + np.log(np.exp(eta - m[:, None]).sum(1))).sum() \
            - 0.5 * (pen[:, None] * B ** 2).sum()

    ll = loglik(B)
    for _ in range(max_iter):
        P = softmax(np.column_stack([np.zeros(n), X @ B]) + off)[:, 1:]
        G = X.T @ (Y - P) - pen[:, None] * B
        H = np.zeros((k * J, k * J))
        for a in range(J):
            for b in range(a, J):
                w = P[:, a] * ((a == b) - P[:, b])
                blk = X.T @ (X * w[:, None])
                if a == b:
                    blk = blk + np.diag(pen)
                H[a * k:(a + 1) * k, b * k:(b + 1) * k] = blk
                H[b * k:(b + 1) * k, a * k:(a + 1) * k] = blk.T
        step = np.linalg.solve(H, G.T.ravel()).reshape(J, k).T
        t = 1.0
        while (new := loglik(B + t * step)) < ll and t > 1e-6:
            t /= 2
        B, gain, ll = B + t * step, new - ll, new
        if abs(gain) < tol * abs(ll):
            break
    else:
        raise RuntimeError("multinomial logit did not converge")
    se = np.sqrt(np.diag(np.linalg.inv(H))).reshape(J, k).T
    zero = np.zeros((k, 1))
    return np.hstack([zero, B]), np.hstack([zero, se])


def outcome_code() -> pl.Expr:
    return (pl.when(pl.col("outcome") == "default").then(DEFAULT)
            .when(pl.col("outcome") == "prepay").then(PREPAY)
            .otherwise(pl.col("next_dlq")).cast(pl.Int8))


def usable(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.select(RAW).with_columns(y=outcome_code()).filter(
        pl.col("dlq").is_between(0, 2), pl.col("y").is_not_null(), pl.col("mtm_ltv").is_not_null())


def training_sample(panel: pl.LazyFrame, asof_q: int, cap: int = 150_000, extra=None):
    """Outcome-based sample: at most ~`cap` rows per outcome (2x for current).

    Sampling on the outcome leaves every slope of a multinomial logit
    consistent and shifts only the intercepts, by log(sampling rate), which is
    passed to the fit as an offset. The draw is a fixed function of the loan
    number and quarter, so it is reproducible.
    """
    base = usable(training_rows(panel, asof_q)).with_columns(cur=pl.col("dlq") == 0)
    if extra is not None:
        base = base.filter(extra)
    counts = base.group_by("cur", "y").agg(n=pl.len()).collect(engine="streaming")
    counts = counts.with_columns(
        rate=(cap * pl.when(pl.col("y") == 0).then(2).otherwise(1) / pl.col("n")).clip(0, 1))
    u = ((pl.col("loan_id").str.slice(5).cast(pl.Int64) * 7919 + pl.col("q") * 104729) % 10007) / 10007
    df = (base.join(counts.lazy().select("cur", "y", "rate"), on=["cur", "y"])
          .filter(u < pl.col("rate")).collect(engine="streaming").sort("loan_id", "q"))
    return df, counts


@dataclass
class PDModel:
    asof_q: int
    beta: dict[str, np.ndarray]  # "current", "delinquent": (features, outcomes)
    se: dict[str, np.ndarray]
    counts: pl.DataFrame  # full training population behind the sample

    def proba(self, X: np.ndarray, which: str) -> np.ndarray:
        return softmax(X @ self.beta[which])

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        X, cur = design(df), (df["dlq"] == 0).to_numpy()
        out = np.empty((len(X), N_OUT))
        out[cur] = self.proba(X[cur], "current")
        out[~cur] = self.proba(X[~cur], "delinquent")
        return out

    def table(self) -> pl.DataFrame:
        return pl.DataFrame([
            {"model": m, "feature": f, "outcome": OUTCOMES[j],
             "coef": float(self.beta[m][i, j]), "se": float(self.se[m][i, j])}
            for m in self.beta for i, f in enumerate(NAMES) for j in range(1, N_OUT)])


def fit_pd(panel: pl.LazyFrame, asof_q: int, extra=None) -> tuple[PDModel, pl.DataFrame]:
    df, counts = training_sample(panel, asof_q, extra=extra)
    beta, se = {}, {}
    for name, cur in (("current", True), ("delinquent", False)):
        part = df.filter(pl.col("cur") == cur)
        X, y = design(part), part["y"].to_numpy()
        rates = counts.filter(pl.col("cur") == cur).sort("y")["rate"].to_numpy()
        keep = X.std(axis=0) > 0  # e.g. HARP does not exist before 2009
        keep[0] = True
        b, s = fit_mnlogit(X[:, keep], y, offset=np.log(rates))
        beta[name], se[name] = np.zeros((X.shape[1], N_OUT)), np.zeros((X.shape[1], N_OUT))
        beta[name][keep], se[name][keep] = b, s
    return PDModel(asof_q, beta, se, counts), df
