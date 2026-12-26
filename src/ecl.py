"""Roll the transition model forward and turn it into expected losses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from src import lgd as L
from src.ead import scheduled_balance
from src.pd_model import DEFAULT, PREPAY, PDModel, assemble, dynamic_design, static_design


@dataclass
class MacroPath:
    """State-level paths. Column j is quarter asof_q - 4 + j."""
    states: list[str]
    asof_q: int
    hpi: np.ndarray
    unemp: np.ndarray
    mortgage: np.ndarray  # national, one value per quarter

    def at(self, h: int) -> int:
        return h + 4


@dataclass
class Projection:
    pd: np.ndarray        # (loans, quarters) marginal default probability
    prepay: np.ndarray
    loss: np.ndarray      # (loans, quarters) expected loss, $
    alive: np.ndarray     # (loans, quarters) survival at end of quarter
    ead: np.ndarray


def project(model: PDModel, lgd: L.LGDModel, book: pl.DataFrame, path: MacroPath, n_q: int,
            incentive=None) -> Projection:
    """Expected defaults, prepayments and losses for each loan and quarter.

    Quarter h -> h+1 uses macro observed at h; LGD uses house prices at h+1.
    `incentive` overrides note rate minus market rate (used for staging only).
    """
    n = book.height
    idx = {s: i for i, s in enumerate(path.states)}
    st = np.array([idx[s] for s in book["state"]])
    S = static_design(book)
    age0 = (path.asof_q - book["orig_q"]).to_numpy()
    upb, rate = book["upb"].to_numpy(), book["rate"].to_numpy()
    left = book["remaining_months"].fill_null(360).to_numpy()
    # value at the as-of date, implied by balance and mark-to-market LTV
    value0 = upb / (book["mtm_ltv"].to_numpy() / 100)
    hpi0 = path.hpi[st, path.at(0)]
    fl = L.flags(book)
    dlq0 = book["dlq"].to_numpy()
    live = np.column_stack([(dlq0 == k).astype(float) for k in range(3)])
    # Loan features never change, so their part of the score is computed once.
    k_dyn = slice(1 + S.shape[1], 1 + S.shape[1] + 12)
    fixed = {m: assemble(S, np.zeros((n, 12)), 0.0) @ b for m, b in model.beta.items()}
    bump60 = np.exp(model.beta["delinquent"][-1])
    out = {k: np.zeros((n, n_q), np.float32) for k in ("pd", "prepay", "loss", "alive", "ead")}
    for h in range(n_q):
        j = path.at(h)
        bal = scheduled_balance(upb, rate, left, 3 * h)
        open_ = left > 3 * h
        mtm = 100 * bal / (value0 * path.hpi[st, j] / hpi0)
        inc = rate - path.mortgage[j] if incentive is None else incentive
        dyn = dynamic_design(mtm, age0 + h, inc, path.unemp[st, j] - path.unemp[st, j - 4],
                             path.hpi[st, j] / path.hpi[st, j - 4] - 1)
        e0 = np.exp(np.minimum(fixed["current"] + dyn @ model.beta["current"][k_dyn], 50))
        e1 = np.exp(np.minimum(fixed["delinquent"] + dyn @ model.beta["delinquent"][k_dyn], 50))
        e2 = e1 * bump60
        flow = sum(live[:, [k]] * e / e.sum(1, keepdims=True) for k, e in enumerate((e0, e1, e2)))
        flow = np.where(open_[:, None], flow, 0.0)  # matured loans leave
        ltv_d = 100 * bal / (value0 * path.hpi[st, j + 1] / hpi0)
        g = lgd.predict(L.lgd_design(ltv_d, *fl, bal))
        live = flow[:, :3]
        out["pd"][:, h], out["prepay"][:, h] = flow[:, DEFAULT], flow[:, PREPAY]
        out["loss"][:, h] = flow[:, DEFAULT] * bal * g
        out["alive"][:, h], out["ead"][:, h] = live.sum(1), bal
    return Projection(**out)


def discount(loss: np.ndarray, annual_rate_pct: np.ndarray) -> np.ndarray:
    """Per-loan present value of quarterly expected losses at the note rate."""
    t = np.arange(1, loss.shape[1] + 1) / 4
    return (loss * (1 + annual_rate_pct[:, None] / 100) ** -t).sum(1)
