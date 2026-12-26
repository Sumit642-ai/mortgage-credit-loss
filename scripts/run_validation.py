"""Out-of-time validation of the champion logit against a LightGBM challenger.

    python scripts/run_validation.py [A] [B]

Both models see the same training sample (outcomes up to the as-of date) and
are scored on every live loan-quarter of the following five years.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import validation as V  # noqa: E402
from src.backtest import TESTS  # noqa: E402
from src.load import q_index, q_label  # noqa: E402
from src.pd_model import DEFAULT, design, fit_pd, usable  # noqa: E402

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
              feature_fraction=0.8, seed=42, deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
PSI_VARS = ["fico", "dti", "mtm_ltv", "rate_incentive", "unemp_chg_4q", "hpi_chg_4q"]


def run(name: str) -> None:
    asof, n_q = TESTS[name]
    T, out = q_index(asof), ROOT / "data" / "derived"
    panel = pl.scan_parquet(ROOT / "data" / "processed" / "panel" / "panel_*.parquet")
    model, train = fit_pd(panel, T)
    # Weights undo the outcome sampling, so LightGBM's output is already a PD.
    # The knots are kept: the challenger gets exactly the champion's inputs.
    X = design(train)
    X = np.column_stack([X, (train["dlq"] == 1).to_numpy()]).astype(np.float32)
    data = lgb.Dataset(X, (train["y"] == DEFAULT).to_numpy(), weight=1 / train["rate"].to_numpy())
    booster = lgb.train(PARAMS, data, 300)
    ref = train.filter(pl.col("q") >= T - 8, pl.col("y") == 0).select(PSI_VARS)
    del X, data, train

    ys, logit, gbm, qs, cur, psi_rows = [], [], [], [], [], []
    for q in range(T, T + n_q):
        d = usable(panel.filter(pl.col("q") == q)).collect()
        Xd = np.column_stack([design(d), (d["dlq"] == 1).to_numpy()]).astype(np.float32)
        ys.append((d["y"] == DEFAULT).to_numpy())
        logit.append(model.predict(d)[:, DEFAULT].astype(np.float32))
        gbm.append(booster.predict(Xd).astype(np.float32))
        cur.append((d["dlq"] == 0).to_numpy())
        qs.append(np.full(d.height, q + 1, np.int32))
        if (q - T) % 4 == 0:
            for v in PSI_VARS:
                s = V.psi(ref[v].cast(pl.Float64).to_numpy(), d[v].cast(pl.Float64).to_numpy())
                psi_rows.append({"feature": v, "quarter": q_label(q), "psi": s, "light": V.psi_light(s)})
    y, q, up = np.concatenate(ys), np.concatenate(qs), np.concatenate(cur)
    preds = {"logit": np.concatenate(logit), "lightgbm": np.concatenate(gbm)}
    rows, cal = [], []
    for m, p in preds.items():
        rows.append({"model": m, "period": "all", **V.discrimination(y, p)})
        # Late loans are easy to rank; these two rows show the harder half.
        rows.append({"model": m, "period": "up to date", **V.discrimination(y[up], p[up])})
        rows.append({"model": m, "period": "30-60 days late", **V.discrimination(y[~up], p[~up])})
        for yr in np.unique(q // 4):
            k = q // 4 == yr
            rows.append({"model": m, "period": str(yr), **V.discrimination(y[k], p[k])})
        cal.append(V.calibration_table(y, p).insert_column(0, pl.lit(m).alias("model")))
        first = q <= T + 4
        cal.append(V.calibration_table(y[first], p[first]).insert_column(0, pl.lit(f"{m}, first year").alias("model")))
    disc = pl.DataFrame(rows)
    disc.write_csv(out / f"test{name}_discrimination.csv")
    pl.concat(cal).write_csv(out / f"test{name}_calibration.csv")
    pl.DataFrame(psi_rows).write_csv(out / f"test{name}_psi.csv")
    print(f"== Test {name}: trained to {asof}, scored {q_label(T + 1)}-{q_label(T + n_q)}")
    for r in rows:
        print("{model:9s}{period:>16s} n={n:>9,} defaults={n_defaults:>6,} AUC={auc:.4f} KS={ks:.3f} pred={predicted_rate:.4%} actual={actual_rate:.4%}".format(**r))


if __name__ == "__main__":
    for t in sys.argv[1:] or ["A", "B"]:
        run(t)
