"""Freeze the model at T, project the book, compare with what happened.

Losses are undiscounted in every column so that forecast and outcome are
like for like. "Actual" is the ultimate disclosed loss, observed to the end of
the data, on loans of the as-of book that first defaulted inside the window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src import lgd as L
from src.ecl import MacroPath, project
from src.ead import scheduled_balance
from src.load import q_index, q_label
from src.pd_model import fit_pd, usable
from src.panel import asof_book, training_rows

TESTS = {"A": ("2006Q4", 20), "B": ("2019Q4", 20)}
MIN_CELL = 50  # smallest group of loans written to data/derived
MIN_EVENTS = 10  # smallest number of defaults, or of loans with a loss, behind a published outcome
BOOK_COLS = ["loan_id", "q", "state", "orig_q", "upb", "rate", "remaining_months", "mtm_ltv", "dlq",
             "fico", "dti", "occupancy", "purpose", "channel", "first_time_buyer", "n_borrowers",
             "mi_pct", "orig_term", "orig_upb", "harp"]


def macro_path(macro: pl.DataFrame, asof_q: int, n_q: int, kind: str) -> MacroPath:
    """'actual' = what happened; 'flat' = as-of levels held; 'trend' = each
    state's own average house price growth up to the as-of date, rates flat."""
    last = asof_q + n_q
    m = macro.filter(pl.col("q").is_between(asof_q - 4, last if kind == "actual" else asof_q))
    states = sorted(set(macro["state"]))
    def grid(c):
        w = m.pivot(on="q", index="state", values=c, sort_columns=False).sort("state")
        cols = [str(q) for q in range(asof_q - 4, (last if kind == "actual" else asof_q) + 1)]
        return w.select(cols).to_numpy().astype(float)
    hpi, un, mr = grid("hpi"), grid("unemp"), grid("mortgage_rate")
    if kind != "actual":
        ext = lambda a: np.hstack([a, np.repeat(a[:, [-1]], n_q, axis=1)])
        un, mr, base = ext(un), ext(mr), hpi[:, [-1]]
        g = np.zeros((len(states), 1))
        if kind == "trend":
            h = macro.filter(pl.col("q") <= asof_q, pl.col("hpi").is_not_null()).sort("q")
            r = h.group_by("state").agg(g=(pl.col("hpi").last() / pl.col("hpi").first()).log()
                                        / (pl.col("q").last() - pl.col("q").first())).sort("state")
            g = r["g"].to_numpy()[:, None]
        hpi = np.hstack([hpi, base * np.exp(g * np.arange(1, n_q + 1))])
    if not np.isfinite(np.hstack([hpi, un, mr])).all():
        raise ValueError(f"macro path '{kind}' has gaps")
    return MacroPath(states, asof_q, hpi, un, mr[0])


def load_book(panel: pl.LazyFrame, asof_q: int) -> tuple[pl.DataFrame, dict]:
    raw = asof_book(panel, asof_q).select(BOOK_COLS).collect(engine="streaming").sort("loan_id")
    book = raw.filter(pl.col("dlq").is_between(0, 2), pl.col("mtm_ltv").is_not_null(), pl.col("upb") > 0)
    return book, {"loans": book.height, "upb": float(book["upb"].sum()), "dropped": raw.height - book.height}


def naive(panel: pl.LazyFrame, book: pl.DataFrame, asof_q: int, n_q: int, mean_lgd: float):
    """R1: one historical default, prepayment and loss rate for every loan."""
    r = usable(training_rows(panel, asof_q)).select(
        d=(pl.col("y") == 3).mean(), p=(pl.col("y") == 4).mean()).collect(engine="streaming")
    d, p = r["d"][0], r["p"][0]
    s = (1 - d - p) ** np.arange(n_q)
    left = book["remaining_months"].fill_null(360).to_numpy()
    bal = np.column_stack([scheduled_balance(book["upb"].to_numpy(), book["rate"].to_numpy(), left, 3 * h)
                           for h in range(n_q)])
    pd_ = (s * d) * (bal > 0)
    return pd_, pd_ * bal * mean_lgd, {"default_rate_q": d, "prepay_rate_q": p}


def actual_outcomes(book: pl.DataFrame, defaults: pl.DataFrame, asof_q: int, n_q: int) -> pl.DataFrame:
    d = defaults.filter(pl.col("outcome_q").is_between(asof_q + 1, asof_q + n_q)).select(
        "loan_id", dq="outcome_q", upb_d="upb", ltv_d="ltv_default", liquidated="liquidated",
        undisclosed="loss_undisclosed", loss_a=pl.col("actual_loss").fill_null(0.0),
        assisted=(pl.col("assistance_plan") == "F").fill_null(False) | (pl.col("disaster_dlq") == "Y").fill_null(False))
    return book.join(d, on="loan_id", how="left", maintain_order="left").with_columns(
        pl.col("loss_a", "upb_d").fill_null(0.0), hit=pl.col("dq").is_not_null())


BANDS = {
    "vintage": pl.col("orig_q") // 4,
    "fico": pl.when(pl.col("fico").is_null() | (pl.col("fico") <= 300)).then(pl.lit("missing"))
        .otherwise(pl.col("fico").cut([619, 659, 699, 739], labels=["<620", "620-659", "660-699", "700-739", "740+"]).cast(pl.String)),
    "mtm_ltv": pl.col("mtm_ltv").cut([50, 60, 70, 80, 90], labels=["<=50", "50-60", "60-70", "70-80", "80-90", ">90"]).cast(pl.String),
    "state": pl.col("state"),
    "delinquency": pl.col("dlq").replace_strict({0: "current", 1: "30 days", 2: "60 days"}),
}


def hide_small(d: pl.DataFrame) -> pl.DataFrame:
    """Published tables must not reveal single loans (Freddie Mac terms): blank outcomes that rest on
    fewer than MIN_EVENTS loans and round the other losses to $1,000. Drops `loss_loans`."""
    few_loss = (pl.col("loss_loans") < MIN_EVENTS) | (pl.col("actual_defaults") < MIN_EVENTS)
    return d.with_columns(
        actual_loss=pl.when(few_loss).then(None).otherwise((pl.col("actual_loss") / 1000).round() * 1000),
        actual_defaults=pl.when(pl.col("actual_defaults") < MIN_EVENTS).then(None).otherwise(pl.col("actual_defaults")),
    ).drop("loss_loans")


RUNS = (("R2", "flat", "champion"), ("R2_trend", "trend", "champion"), ("R3", "actual", "champion"),
        ("R2_struct", "flat", "structural"), ("R3_struct", "actual", "structural"))


def run_test(root: Path, name: str) -> dict:
    return run_asof(root, name, *TESTS[name])


def run_asof(root: Path, name: str, asof: str, n_q: int, runs=RUNS) -> dict:
    """Freeze at `asof`, project `n_q` quarters under `runs` (R2 and R3 are required)."""
    T = q_index(asof)
    proc = root / "data" / "processed"
    panel = pl.scan_parquet(proc / "panel" / "panel_*.parquet")
    macro = pl.read_parquet(proc / "macro.parquet")
    defaults = pl.read_parquet(proc / "defaults.parquet")

    model, _ = fit_pd(panel, T)
    lgd = L.fit_lgd(defaults, T)
    alt = L.fit_structural(defaults, T, lgd)
    book, info = load_book(panel, T)
    paid = panel.filter(pl.col("outcome") == "prepay", pl.col("outcome_q").is_between(T + 1, T + n_q)).select(
        "loan_id", prepaid_a=pl.lit(True)).collect(engine="streaming")
    act = actual_outcomes(book, defaults, T, n_q).join(paid, on="loan_id", how="left", maintain_order="left").with_columns(
        pl.col("prepaid_a").fill_null(False))

    pds, losses, prepaid = {}, {}, {}
    pds["R1"], losses["R1"], rates = naive(panel, book, T, n_q, lgd.mean_lgd)
    for run, kind, which in runs:
        p = project(model, lgd if which == "champion" else alt, book, macro_path(macro, T, n_q, kind), n_q)
        pds[run], losses[run], prepaid[run] = p.pd, p.loss, float(p.prepay.sum())
        del p

    # Model LGD applied to the loans that really defaulted: splits model error.
    hit = act.filter("hit")
    Xh, uh = L.lgd_design(hit["ltv_d"].to_numpy(), *L.flags(hit), hit["upb_d"].to_numpy()), hit["upb_d"].to_numpy()
    loss_model_lgd = float((lgd.predict(Xh) * uh).sum())
    p_liq, sev_m = lgd.parts(Xh)

    upb, n = info["upb"], info["loans"]
    la = act["loss_a"].to_numpy()
    disclosed = hit.filter(pl.col("liquidated") & ~pl.col("undisclosed"))
    sev = float(disclosed["loss_a"].sum() / disclosed["upb_d"].sum())
    und = hit.filter("undisclosed")
    A = float(la.sum())
    rows = [{"run": r, "defaults": float(pds[r].sum()), "default_rate": float(pds[r].sum()) / n,
             "loss": float(losses[r].sum()), "loss_rate": float(losses[r].sum()) / upb,
             "loss_vs_actual": float(losses[r].sum()) / A} for r in pds]
    rows.append({"run": "Actual", "defaults": float(hit.height), "default_rate": hit.height / n,
                 "loss": A, "loss_rate": A / upb, "loss_vs_actual": 1.0})
    L2, L3 = (float(losses[r].sum()) for r in ("R2", "R3"))
    facts = {
        "test": name, "asof": asof, "window": f"{q_label(T + 1)}-{q_label(T + n_q)}",
        "book_loans": n, "book_upb": upb, "book_dropped": info["dropped"],
        "train_loan_quarters": int(model.counts["n"].sum()),
        "train_defaults": int(model.counts.filter(pl.col("y") == 3)["n"].sum()),
        "lgd_train_defaults": lgd.n_defaults, "lgd_train_liquidations": lgd.n_liquidated,
        "lgd_train_mean": lgd.mean_lgd, "naive_default_rate_q": rates["default_rate_q"],
        "actual_default_upb": float(hit["upb_d"].sum()), "actual_lgd": A / float(hit["upb_d"].sum()),
        "model_lgd_on_actual_defaults": loss_model_lgd / float(hit["upb_d"].sum()),
        "structural_lgd_on_actual_defaults": float((alt.predict(Xh) * uh).sum() / uh.sum()),
        "structural_ratios": {"cost": alt.cost_ratio, "proceeds": alt.proceeds_ratio, "mi": alt.mi_ratio},
        "liquidation_rate_model": float(p_liq.mean()), "liquidation_rate_actual": float(hit["liquidated"].mean()),
        "severity_model": float((sev_m * p_liq * uh).sum() / (p_liq * uh).sum()), "severity_actual": sev,
        "actual_prepaid": int(act["prepaid_a"].sum()),
        "actual_loss_se": float(la.std() * np.sqrt(n)),
        "liquidations": int(hit["liquidated"].sum()), "loss_undisclosed_loans": und.height,
        "actual_loss_if_undisclosed_at_mean_severity": A + sev * float(und["upb_d"].sum()),
        "defaults_in_forbearance_or_disaster": int(hit["assisted"].sum()),
        "total_gap": A - L2, "forecast_error": L3 - L2, "model_error": A - L3,
        "model_error_default_part": loss_model_lgd - L3, "model_error_lgd_part": A - loss_model_lgd,
        "prepaid_R2": prepaid["R2"], "prepaid_R3": prepaid["R3"],
    }
    seg = []
    base = act.select("hit", "loss_a", "upb", *[e.alias(f"_{k}") for k, e in BANDS.items()]).with_columns(
        **{f"d_{r}": pl.Series(pds[r].sum(1).astype(float)) for r in pds},
        **{f"l_{r}": pl.Series(losses[r].sum(1).astype(float)) for r in pds})
    for k in BANDS:
        seg.append(base.group_by(band=pl.col(f"_{k}").cast(pl.String)).agg(
            loans=pl.len(), upb=pl.col("upb").sum(), actual_defaults=pl.col("hit").sum(), actual_loss=pl.col("loss_a").sum(),
            loss_loans=(pl.col("loss_a") != 0).sum(),
            **{f"defaults_{r}": pl.col(f"d_{r}").sum() for r in pds}, **{f"loss_{r}": pl.col(f"l_{r}").sum() for r in pds},
        ).filter(pl.col("loans") >= MIN_CELL).sort("band").insert_column(0, pl.lit(k).alias("segment")))
    byq = hit.group_by("dq").agg(actual_defaults=pl.len(), actual_loss=pl.col("loss_a").sum(), loss_loans=(pl.col("loss_a") != 0).sum())
    quarters = pl.DataFrame({"dq": np.arange(T + 1, T + n_q + 1, dtype=np.int32),
                             **{f"defaults_{r}": pds[r].sum(0).astype(float) for r in pds},
                             **{f"loss_{r}": losses[r].sum(0).astype(float) for r in pds}}).join(byq, on="dq", how="left")
    quarters = quarters.with_columns(quarter=pl.col("dq").map_elements(q_label, return_dtype=pl.String)).drop("dq")
    return {"summary": pl.DataFrame(rows), "facts": facts, "lgd_model": lgd, "segments": hide_small(pl.concat(seg)),
            "quarters": hide_small(quarters.sort("quarter")), "coefficients": model.table(),
            "lgd": pl.DataFrame({"feature": L.NAMES, "p_liquidation": lgd.b_liq, "severity": lgd.b_sev})}
