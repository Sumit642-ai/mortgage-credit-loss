"""Parse Freddie Mac Single-Family Loan-Level Dataset files to typed Parquet.

Layout source: file_layout_july_2026.xlsx and General User Guide, Release 48
(October 2026). Column order and count changed from earlier releases, so the
field count of every file is checked before it is read.
"""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import polars as pl

ORIG_COLS = [
    "fico", "first_payment_date", "first_time_buyer", "maturity_date", "msa",
    "mi_pct", "units", "occupancy", "cltv", "dti", "orig_upb", "ltv",
    "orig_rate", "channel", "prepay_penalty", "amort_type", "state",
    "property_type", "postal_code", "loan_id", "purpose", "orig_term",
    "n_borrowers", "seller", "super_conforming", "pre_harp_loan_id",
    "special_program", "harp", "valuation_method", "interest_only",
    "vantage_score",
]

PERF_COLS = [
    "loan_id", "period", "upb", "dlq_status", "loan_age", "remaining_months",
    "defect_date", "mod_flag", "zb_code", "zb_date", "rate",
    "non_interest_upb", "ddlpi", "mi_recoveries", "net_sale_proceeds",
    "non_mi_recoveries", "expenses", "legal_costs", "maintenance_costs",
    "taxes_insurance", "misc_expenses", "actual_loss", "cum_mod_cost",
    "step_mod", "payment_deferral", "eltv", "zb_removal_upb",
    "delinquent_interest", "disaster_dlq", "assistance_plan",
    "current_mod_cost", "interest_bearing_upb", "mi_cancelled", "servicer",
    "cramdown_cost",
]

ORIG_NUMERIC = {
    "fico": pl.Int32, "first_payment_date": pl.Int32, "maturity_date": pl.Int32,
    "mi_pct": pl.Int32, "units": pl.Int32, "cltv": pl.Int32, "dti": pl.Int32,
    "orig_upb": pl.Float64, "ltv": pl.Int32, "orig_rate": pl.Float64,
    "orig_term": pl.Int32, "n_borrowers": pl.Int32,
}
ORIG_TEXT = [
    "loan_id", "first_time_buyer", "occupancy", "channel", "amort_type",
    "state", "property_type", "purpose", "harp", "interest_only",
]
# "Not Available" codes from the User Guide.
ORIG_MISSING = {
    "fico": 9999, "mi_pct": 999, "units": 99, "cltv": 999, "dti": 999,
    "ltv": 999, "n_borrowers": 99,
}
TEXT_MISSING = {
    "first_time_buyer": "9", "occupancy": "9", "channel": "9",
    "property_type": "99", "purpose": "9",
}

PERF_NUMERIC = {
    "period": pl.Int32, "upb": pl.Float64, "loan_age": pl.Int32,
    "remaining_months": pl.Int32, "defect_date": pl.Int32, "zb_date": pl.Int32,
    "rate": pl.Float64, "non_interest_upb": pl.Float64, "ddlpi": pl.Int32,
    "mi_recoveries": pl.Float64, "net_sale_proceeds": pl.Float64,
    "non_mi_recoveries": pl.Float64, "expenses": pl.Float64,
    "actual_loss": pl.Float64, "zb_removal_upb": pl.Float64,
    "delinquent_interest": pl.Float64,
}
PERF_TEXT = [
    "loan_id", "dlq_status", "mod_flag", "zb_code", "payment_deferral",
    "disaster_dlq", "assistance_plan",
]


class LayoutError(ValueError):
    """The file does not have the number of fields the layout says it should."""


def check_layout(path: Path, cols: list[str]) -> None:
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline().rstrip("\r\n")
    n = len(first.split("|"))
    if n != len(cols):
        raise LayoutError(
            f"{path.name}: {n} fields, layout expects {len(cols)}. "
            "The release layout has probably changed: update src/load.py from "
            "the current file layout before going further."
        )


def _scan(path: Path, cols: list[str], numeric: dict, text: list[str]) -> pl.LazyFrame:
    """Read as text, then cast. `n_cast_failures` counts non-blank values that
    were not valid numbers, so bad fields are reported, not silently nulled."""
    check_layout(path, cols)
    raw = pl.scan_csv(
        path, separator="|", has_header=False, new_columns=cols,
        schema_overrides=[pl.String] * len(cols), quote_char=None,
        encoding="utf8-lossy",
    ).select(
        pl.col(c).str.strip_chars().replace("", None) for c in [*text, *numeric]
    )
    failures = pl.sum_horizontal(
        (pl.col(c).is_not_null() & pl.col(c).cast(t, strict=False).is_null())
        .cast(pl.Int32)
        for c, t in numeric.items()
    ).alias("n_cast_failures")
    return raw.with_columns(
        failures, *(pl.col(c).cast(t, strict=False) for c, t in numeric.items())
    )


def scan_origination(path: Path) -> pl.LazyFrame:
    return (
        _scan(path, ORIG_COLS, ORIG_NUMERIC, ORIG_TEXT)
        .with_columns(
            pl.when(pl.col(c) != v).then(pl.col(c)).alias(c)
            for c, v in (ORIG_MISSING | TEXT_MISSING).items()
        )
        # Loan identifier is PYYQnXXXXXXX: origination year and quarter.
        .with_columns(orig_q=orig_quarter(pl.col("loan_id")))
    )


def scan_performance(path: Path) -> pl.LazyFrame:
    return _scan(path, PERF_COLS, PERF_NUMERIC, PERF_TEXT).with_columns(
        zb_code=pl.col("zb_code").str.zfill(2),
        # Months past due; null for RA (REO acquisition) and XX (not available).
        dlq=pl.col("dlq_status").cast(pl.Int32, strict=False),
        is_reo=pl.col("dlq_status").eq("RA").fill_null(False),
    )


def orig_quarter(loan_id: pl.Expr) -> pl.Expr:
    yy = loan_id.str.slice(1, 2).cast(pl.Int32, strict=False)
    year = pl.when(yy >= 90).then(1900 + yy).otherwise(2000 + yy)
    q = loan_id.str.slice(4, 1).cast(pl.Int32, strict=False)
    return year * 4 + q - 1


def quarter_of(period: pl.Expr) -> pl.Expr:
    """YYYYMM -> integer quarter index (year * 4 + quarter - 1)."""
    return (period // 100) * 4 + (period % 100 - 1) // 3


def q_index(label: str) -> int:
    """'2006Q4' -> integer quarter index."""
    year, q = label.upper().replace(" ", "").split("Q")
    if not 1 <= int(q) <= 4:
        raise ValueError(label)
    return int(year) * 4 + int(q) - 1


def q_label(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def find_vintages(raw_dir: Path) -> dict[int, Path]:
    """Sample zips named sample_YYYY.zip, as downloaded from Clarity."""
    return {
        int(p.stem.split("_")[1]): p
        for p in sorted(Path(raw_dir).glob("sample_[0-9][0-9][0-9][0-9].zip"))
    }


def convert_vintage(zip_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """One vintage zip -> typed origination and performance Parquet files."""
    year = zip_path.stem.split("_")[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp, zipfile.ZipFile(zip_path) as z:
        members = {Path(m).name: m for m in z.namelist()}
        for kind, scan in (("orig", scan_origination), ("perf", scan_performance)):
            name = f"sample_{kind}_{year}.txt"
            if name not in members:
                raise FileNotFoundError(f"{name} not in {zip_path.name}: {sorted(members)}")
            txt = Path(tmp) / name
            with z.open(members[name]) as src, open(txt, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            out = out_dir / f"{kind}_{year}.parquet"
            scan(txt).sink_parquet(out)
            txt.unlink()
            outputs.append(out)
    return outputs[0], outputs[1]
