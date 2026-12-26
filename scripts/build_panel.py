"""Freddie Mac sample zips -> DQ gate -> loan-quarter panel.

    python scripts/build_panel.py [--years 2004 2005] [--ignore-dq]

Needs data/raw/freddie/sample_YYYY.zip and a prior download_macro.py run.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "3")  # per worker process

import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import dq, load, panel  # noqa: E402

PROC, DERIVED = ROOT / "data" / "processed", ROOT / "data" / "derived"


TYPED, PANEL = PROC / "loans", PROC / "panel"


def parse(job: tuple[int, Path]) -> int:
    """Parse one vintage if needed; return its last performance month."""
    year, z = job
    outs = [TYPED / f"{k}_{year}.parquet" for k in ("orig", "perf")]
    if not all(o.exists() and o.stat().st_mtime > z.stat().st_mtime for o in outs):
        load.convert_vintage(z, TYPED)
    return pl.scan_parquet(outs[1]).select(pl.col("period").max()).collect().item()


def build(job: tuple[int, int]) -> tuple[pl.DataFrame, dict]:
    year, max_period = job
    macro = pl.scan_parquet(PROC / "macro.parquet").drop("national_fallback")
    orig = pl.scan_parquet(TYPED / f"orig_{year}.parquet")
    perf = pl.scan_parquet(TYPED / f"perf_{year}.parquet")
    report = dq.run_checks(orig, perf).insert_column(0, pl.lit(year).alias("vintage"))
    out = PANEL / f"panel_{year}.parquet"
    panel.add_macro(panel.build_panel(orig, perf, max_period), macro).collect().write_parquet(out)
    return report, {"vintage": year, **panel.reconcile(orig, perf, pl.scan_parquet(out))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ignore-dq", action="store_true", help="report failures but continue")
    args = ap.parse_args()

    zips = load.find_vintages(ROOT / "data" / "raw" / "freddie")
    if args.years:
        zips = {y: z for y, z in zips.items() if y in args.years}
    if not zips:
        sys.exit("No sample_YYYY.zip in data/raw/freddie. See README, 'Getting the loan data'.")
    for d in (TYPED, PANEL, DERIVED):
        d.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(args.workers) as ex:
        # Cutoff is dataset-wide: a vintage that has fully run off ends earlier.
        max_period = max(ex.map(parse, zips.items()))
        print(f"parsed {len(zips)} vintages; performance cutoff {max_period}", flush=True)
        results = list(ex.map(build, [(y, max_period) for y in zips]))

    report = pl.concat([r for r, _ in results])
    counts = pl.DataFrame([c for _, c in results])
    if not args.years:  # a partial run must not overwrite the full evidence
        report.write_csv(DERIVED / "dq_report.csv")
        counts.write_csv(DERIVED / "panel_reconciliation.csv")
    print(counts.drop("vintage").sum().to_dicts()[0])
    print(f"DQ: {report['status'].value_counts().to_dicts()}")
    try:
        dq.gate(report)
    except dq.DataQualityError as e:
        if not args.ignore_dq:
            sys.exit(str(e))
        print(e)


if __name__ == "__main__":
    main()
