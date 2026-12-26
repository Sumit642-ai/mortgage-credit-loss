"""Data-quality gate. Every check reports its count AND its base.

`max_rate` is the tolerated share of bad rows; FAIL above it. The tolerances
are initial settings chosen before seeing the data: review them against the
first real run and record any change in the validation report.
"""
from __future__ import annotations

import polars as pl

from src.load import quarter_of
from src.macro import STATES, TERRITORIES
from src.panel import CREDIT_CODES, OTHER_EXIT_CODES, PREPAY_CODE

LOSS_TOLERANCE = 1.0  # dollars


class DataQualityError(RuntimeError):
    pass


def _row(check: str, n_bad: int | None, n_total: int, max_rate: float) -> dict:
    n_bad = int(n_bad or 0)
    rate = n_bad / n_total if n_total else 0.0
    status = "NO DATA" if n_total == 0 else "FAIL" if rate > max_rate else "PASS"
    return {"check": check, "n_bad": n_bad, "n_total": n_total,
            "bad_rate": rate, "max_rate": max_rate, "status": status}


def rebuilt_loss() -> pl.Expr:
    """Actual loss from its parts. Per the guide, recoveries and proceeds are
    stored as negatives, so every component is added."""
    parts = ["net_sale_proceeds", "delinquent_interest", "expenses",
             "mi_recoveries", "non_mi_recoveries"]
    return pl.col("zb_removal_upb") + pl.sum_horizontal(pl.col(c).fill_null(0) for c in parts)


def run_checks(orig: pl.LazyFrame, perf: pl.LazyFrame) -> pl.DataFrame:
    rows = []

    o = orig.select(
        n=pl.len(),
        dup=pl.len() - pl.col("loan_id").n_unique(),
        cast=(pl.col("n_cast_failures") > 0).sum(),
        fico_rng=(~pl.col("fico").is_between(300, 850)).sum(),
        fico_n=pl.col("fico").count(),
        ltv_rng=(~pl.col("ltv").is_between(1, 998)).sum(),
        ltv_n=pl.col("ltv").count(),
        dti_rng=(~pl.col("dti").is_between(0, 65)).sum(),
        dti_n=pl.col("dti").count(),
        rate_rng=(~pl.col("orig_rate").is_between(0.5, 20)).fill_null(True).sum(),
        upb_rng=(pl.col("orig_upb") <= 0).fill_null(True).sum(),
        state=(~pl.col("state").is_in(STATES + TERRITORIES)).fill_null(True).sum(),
        vintage=pl.col("orig_q").is_null().sum(),
        fico_null=pl.col("fico").is_null().sum(),
        ltv_null=pl.col("ltv").is_null().sum(),
    ).collect().row(0, named=True)
    rows += [
        _row("orig: duplicate loan id", o["dup"], o["n"], 0),
        _row("orig: non-numeric value in numeric field", o["cast"], o["n"], 0),
        _row("orig: FICO outside 300-850", o["fico_rng"], o["fico_n"], 0),
        _row("orig: LTV outside 1-998", o["ltv_rng"], o["ltv_n"], 0),
        _row("orig: DTI outside 0-65", o["dti_rng"], o["dti_n"], 0),
        _row("orig: note rate missing or outside 0.5-20", o["rate_rng"], o["n"], 0),
        _row("orig: original UPB missing or <= 0", o["upb_rng"], o["n"], 0),
        _row("orig: unknown state", o["state"], o["n"], 0),
        _row("orig: loan id without vintage", o["vintage"], o["n"], 0),
        _row("orig: FICO missing", o["fico_null"], o["n"], 0.02),
        _row("orig: LTV missing", o["ltv_null"], o["n"], 0.01),
    ]

    codes = [PREPAY_CODE, *CREDIT_CODES, *OTHER_EXIT_CODES]
    month = pl.col("period") % 100
    abs_month = (pl.col("period") // 100) * 12 + month
    prev = lambda c: pl.col(c).shift(1).over("loan_id")
    seq = perf.sort("loan_id", "period").with_columns(m=abs_month).with_columns(
        dm=pl.col("m") - prev("m"), ddlq=pl.col("dlq") - prev("dlq"), prev_zb=prev("zb_code"),
    )
    p = seq.select(
        n=pl.len(),
        cast=(pl.col("n_cast_failures") > 0).sum(),
        bad_period=(~month.is_between(1, 12)).fill_null(True).sum(),
        dup=(pl.col("dm") == 0).sum(),
        gap=(pl.col("dm") > 1).sum(),
        steps=pl.col("dm").count(),
        # Delinquency can rise by at most one month per month elapsed.
        jump=(pl.col("ddlq") > pl.col("dm")).sum(),
        jump_n=pl.col("ddlq").count(),
        after_zb=pl.col("prev_zb").is_not_null().sum(),
        bad_zb=(~pl.col("zb_code").is_in(codes)).sum(),
        zb_n=pl.col("zb_code").count(),
        neg_upb=(pl.col("upb") < 0).sum(),
        bad_dlq=(pl.col("dlq").is_null() & ~pl.col("is_reo")
                 & (pl.col("dlq_status") != "XX").fill_null(True)).sum(),
    ).collect().row(0, named=True)
    orphans = perf.select("loan_id").unique().join(
        orig.select("loan_id"), on="loan_id", how="anti").select(pl.len()).collect().item()
    n_loans = perf.select(pl.col("loan_id").n_unique()).collect().item()
    early = (
        perf.group_by("loan_id").agg(first=quarter_of(pl.col("period").min()))
        .join(orig.select("loan_id", "orig_q"), on="loan_id")
        .select((pl.col("first") < pl.col("orig_q")).sum()).collect().item()
    )
    rows += [
        _row("perf: non-numeric value in numeric field", p["cast"], p["n"], 0),
        _row("perf: invalid period", p["bad_period"], p["n"], 0),
        _row("perf: duplicate loan-month", p["dup"], p["n"], 0),
        _row("perf: loan not in origination file", orphans, n_loans, 0),
        _row("perf: first month before origination quarter", early, n_loans, 0.001),
        _row("perf: missing month inside a loan's history", p["gap"], p["steps"], 0.001),
        _row("perf: impossible delinquency jump", p["jump"], p["jump_n"], 0.001),
        _row("perf: record after zero balance", p["after_zb"], p["n"], 0),
        _row("perf: unknown zero-balance code", p["bad_zb"], p["zb_n"], 0),
        _row("perf: negative UPB", p["neg_upb"], p["n"], 0),
        _row("perf: unreadable delinquency status", p["bad_dlq"], p["n"], 0),
    ]

    gap = (rebuilt_loss() - pl.col("actual_loss")).abs()
    loss = perf.filter(
        pl.col("actual_loss").is_not_null(), pl.col("zb_removal_upb").is_not_null()
    ).select(bad=(gap > LOSS_TOLERANCE).sum(), n=pl.len()).collect().row(0, named=True)
    rows.append(_row("loss: components do not rebuild actual loss", loss["bad"], loss["n"], 0.01))
    return pl.DataFrame(rows)


def gate(report: pl.DataFrame) -> None:
    failed = report.filter(pl.col("status") == "FAIL")
    if failed.height:
        lines = [f"  {r['check']}: {r['n_bad']:,} of {r['n_total']:,}"
                 for r in failed.iter_rows(named=True)]
        raise DataQualityError("Data-quality gate failed:\n" + "\n".join(lines))
