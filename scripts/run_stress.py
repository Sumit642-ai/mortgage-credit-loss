"""Fed 2026 baseline and severely adverse scenarios on the 2025Q4 book.

    python scripts/run_stress.py

Two model versions: fitted on all history, and without the quarters when
forbearance broke the link between delinquency and loss.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import reserve as R, stress as S  # noqa: E402
from src.backtest import BANDS, BOOK_COLS, MIN_CELL  # noqa: E402
from src.ecl import project  # noqa: E402
from src.load import q_index, q_label  # noqa: E402
from src.panel import asof_book  # noqa: E402

VERSIONS = {"all history": None, "without 2020Q2-2021Q4": (q_index("2020Q2"), q_index("2021Q4"))}


def main() -> None:
    T, proc, out = q_index("2025Q4"), ROOT / "data" / "processed", ROOT / "data" / "derived"
    macro = pl.read_parquet(proc / "macro.parquet")
    S.state_betas(macro, T).write_csv(out / "stress_state_betas.csv")
    book = (asof_book(pl.scan_parquet(proc / "panel" / "panel_*.parquet"), T).select(BOOK_COLS)
            .filter(pl.col("dlq").is_between(0, 2), pl.col("mtm_ltv").is_not_null(), pl.col("upb") > 0)
            .collect(engine="streaming").sort("loan_id"))
    upb = float(book["upb"].sum())
    rows, seg, curves = [], [], []
    for ver, exclude in VERSIONS.items():
        model, lgd = R.get_models(ROOT, T, exclude)
        for scen in ("baseline", "severely_adverse"):
            path = S.fed_path(ROOT / "data" / "raw", macro, T, scen)
            _, lq, pq = R.lifetime(model, lgd, book, R.extend(path, macro))
            H = S.HORIZON
            rows.append({"version": ver, "scenario": scen, "loans": book.height, "upb": upb,
                         "defaults": pq[:H].sum(), "default_rate": pq[:H].sum() / book.height,
                         "loss": lq[:H].sum(), "loss_rate": lq[:H].sum() / upb,
                         "lgd": lq[:H].sum() / max(pq[:H].sum(), 1) / (upb / book.height),
                         "lifetime_loss_at_start": lq.sum(), "lifetime_loss_left_at_end": lq[H:].sum()})
            print(rows[-1], flush=True)
            curves += [{"version": ver, "scenario": scen, "quarter": q_label(T + 1 + i), "defaults": pq[i], "loss": lq[i]} for i in range(H)]
            if exclude is None:
                pd_, loss = [], []
                for i in range(0, book.height, R.CHUNK):
                    p = project(model, lgd, book.slice(i, R.CHUNK), path, H)
                    pd_.append(p.pd.sum(1)); loss.append(p.loss.sum(1))
                b = book.with_columns(d=pl.Series(np.concatenate(pd_)).cast(pl.Float64), l=pl.Series(np.concatenate(loss)).cast(pl.Float64))
                for k, e in BANDS.items():
                    seg.append(b.group_by(band=e.cast(pl.String)).agg(loans=pl.len(), upb=pl.col("upb").sum(), defaults=pl.col("d").sum(), loss=pl.col("l").sum())
                               .filter(pl.col("loans") >= MIN_CELL).sort("band")
                               .select(pl.lit(scen).alias("scenario"), pl.lit(k).alias("segment"), pl.all()))
    pl.DataFrame(rows).write_csv(out / "stress_summary.csv")
    pl.DataFrame(curves).write_csv(out / "stress_quarters.csv")
    pl.concat(seg).write_csv(out / "stress_segments.csv")


if __name__ == "__main__":
    main()
