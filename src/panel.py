"""Monthly performance -> loan-quarter panel with competing-risk outcomes.

One row = a loan that is active and has never defaulted at the end of quarter
`q`. Its `outcome` is what happens during quarter q + 1 (`outcome_q`):
"default", "prepay" or "current"; null means not observed (censored). `next_dlq`
is the delinquency at the end of q + 1 for loans still active then.
"""
from __future__ import annotations

import polars as pl

from src.load import quarter_of

PREPAY_CODE = "01"
# Third-party sale, short sale / charge-off, REO disposition, whole loan sale:
# the codes for which the guide says Actual Loss is calculated.
CREDIT_CODES = ["02", "03", "09", "15"]
# Reperforming securitisation and pre-event defect: exits that are neither a
# default nor a voluntary payoff, so they censor the loan.
OTHER_EXIT_CODES = ["16", "96"]
DEFAULT_DLQ = 3  # 90+ days past due


def loan_events(perf: pl.LazyFrame) -> pl.LazyFrame:
    """One row per loan: when it first defaulted, prepaid or otherwise left."""
    in_default = (
        (pl.col("dlq") >= DEFAULT_DLQ).fill_null(False)
        | pl.col("is_reo")
        | pl.col("zb_code").is_in(CREDIT_CODES).fill_null(False)
    )
    period = pl.col("period")
    return (
        perf.group_by("loan_id")
        .agg(
            default_period=period.filter(in_default).min(),
            prepay_period=period.filter(pl.col("zb_code") == PREPAY_CODE).min(),
            other_exit_period=period.filter(
                pl.col("zb_code").is_in(OTHER_EXIT_CODES)
            ).min(),
            last_period=period.max(),
        )
        .with_columns(
            # First event wins: a payoff after a default is not a prepayment.
            prepay_period=pl.when(
                pl.col("default_period").is_null()
                | (pl.col("prepay_period") < pl.col("default_period"))
            ).then(pl.col("prepay_period")),
        )
        .with_columns(
            default_q=quarter_of(pl.col("default_period")),
            prepay_q=quarter_of(pl.col("prepay_period")),
            other_exit_q=quarter_of(pl.col("other_exit_period")),
        )
    )


def last_complete_quarter(max_period: int) -> int:
    q = (max_period // 100) * 4 + (max_period % 100 - 1) // 3
    return q if max_period % 100 % 3 == 0 else q - 1


def build_panel(orig: pl.LazyFrame, perf: pl.LazyFrame, max_period: int) -> pl.LazyFrame:
    """`max_period` is the dataset-wide performance cutoff (YYYYMM)."""
    last_q = last_complete_quarter(max_period)
    events = loan_events(perf).select("loan_id", "default_q", "prepay_q", "other_exit_q")

    snapshot = (
        perf.with_columns(q=quarter_of(pl.col("period")))
        .group_by("loan_id", "q")
        .agg(
            pl.col(
                "period", "upb", "dlq", "loan_age", "remaining_months", "rate",
                "mod_flag", "payment_deferral", "disaster_dlq",
                "assistance_plan", "zb_code",
            ).sort_by("period").last()
        )
        .filter(pl.col("q") <= last_q)
    )
    active = (
        snapshot.join(events, on="loan_id")
        .filter(
            pl.col("zb_code").is_null(),
            pl.col("default_q").is_null() | (pl.col("q") < pl.col("default_q")),
        )
        .drop("zb_code")
    )
    seen_next = active.select("loan_id", q=pl.col("q") - 1, _seen=pl.lit(True), next_dlq="dlq")
    nxt = pl.col("q") + 1
    outcome = (
        pl.when(nxt > last_q).then(None)
        .when(pl.col("default_q") == nxt).then(pl.lit("default"))
        .when(pl.col("prepay_q") == nxt).then(pl.lit("prepay"))
        .when(pl.col("_seen")).then(pl.lit("current"))
        .otherwise(None)
    )
    return (
        active.join(seen_next, on=["loan_id", "q"], how="left")
        .with_columns(outcome=outcome, outcome_q=nxt)
        # Event dates are future information: they must not reach a model.
        .drop("_seen", "default_q", "prepay_q", "other_exit_q")
        .join(orig.drop("n_cast_failures", strict=False), on="loan_id", how="inner")
        .with_columns(orig_value=pl.col("orig_upb") / (pl.col("ltv") / 100))
    )


def add_macro(panel: pl.LazyFrame, macro: pl.LazyFrame) -> pl.LazyFrame:
    """Join state macro at q and at origination; compute mark-to-market LTV.

    `macro` has columns state, q, hpi, unemp, mortgage_rate.
    """
    at_orig = macro.select("state", orig_q="q", hpi_orig="hpi")
    lagged = macro.select("state", q=pl.col("q") + 4, unemp_4q_ago="unemp", hpi_4q_ago="hpi")
    return (
        panel.join(macro, on=["state", "q"], how="left")
        .join(at_orig, on=["state", "orig_q"], how="left")
        .join(lagged, on=["state", "q"], how="left")
        .with_columns(
            mtm_ltv=100 * pl.col("upb")
            / (pl.col("orig_value") * pl.col("hpi") / pl.col("hpi_orig")),
            rate_incentive=pl.col("rate") - pl.col("mortgage_rate"),
            unemp_chg_4q=pl.col("unemp") - pl.col("unemp_4q_ago"),
            hpi_chg_4q=pl.col("hpi") / pl.col("hpi_4q_ago") - 1,
        )
        .drop("unemp_4q_ago", "hpi_4q_ago", "hpi_orig")
    )


def training_rows(panel: pl.LazyFrame, asof_q: int) -> pl.LazyFrame:
    """Rows usable by a model frozen at the end of `asof_q`.

    Filters on `outcome_q`, not `q`: a row dated 2006Q4 carries a 2007Q1
    outcome, so filtering on `q` alone would leak one quarter of the future.
    """
    return panel.filter(pl.col("outcome").is_not_null(), pl.col("outcome_q") <= asof_q)


def asof_book(panel: pl.LazyFrame, asof_q: int) -> pl.LazyFrame:
    """Loans active and never defaulted at the end of `asof_q`, outcomes removed."""
    return panel.filter(pl.col("q") == asof_q).drop("outcome", "outcome_q", "next_dlq")


def reconcile(orig: pl.LazyFrame, perf: pl.LazyFrame, panel: pl.LazyFrame) -> dict[str, int]:
    """Counts tying the panel back to the raw files."""
    ev = loan_events(perf)
    e = ev.select(
        loans_in_perf=pl.len(),
        defaults_in_raw=pl.col("default_q").count(),
        prepays_in_raw=pl.col("prepay_q").count(),
    ).collect().row(0, named=True)
    p = panel.select(
        panel_rows=pl.len(),
        panel_loans=pl.col("loan_id").n_unique(),
        defaults_in_panel=(pl.col("outcome") == "default").sum(),
        prepays_in_panel=(pl.col("outcome") == "prepay").sum(),
    ).collect().row(0, named=True)
    counts = {
        "loans_in_orig": orig.select(pl.len()).collect().item(),
        "perf_rows": perf.select(pl.len()).collect().item(),
        **e, **p,
    }
    # Events with no prior quarter-end row (e.g. payoff in the first quarter
    # seen, a reporting gap, or an incomplete last quarter).
    counts["defaults_not_in_panel"] = counts["defaults_in_raw"] - counts["defaults_in_panel"]
    counts["prepays_not_in_panel"] = counts["prepays_in_raw"] - counts["prepays_in_panel"]
    return counts
