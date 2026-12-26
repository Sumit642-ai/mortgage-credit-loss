import numpy as np
import polars as pl
import pytest

from src import lgd as L
from src.backtest import hide_small
from src.ead import scheduled_balance
from src.ecl import MacroPath, project
from src.pd_model import N_OUT, NAMES, PDModel, fit_mnlogit, softmax


def simulate(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    B = np.array([[0, -1.5, -2.0], [0, 0.8, -0.5], [0, 0.0, 0.6]])
    u = rng.random((n, 1))
    return X, (softmax(X @ B).cumsum(1) < u).sum(1), B


def test_mnlogit_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    X, y, _ = simulate(4000)
    b, se = fit_mnlogit(X, y, n_out=3, ridge=0)
    ref = sm.MNLogit(y, X).fit(disp=0, tol=1e-12)
    assert np.allclose(b[:, 1:], ref.params, atol=1e-5)
    assert np.allclose(se[:, 1:], ref.bse, atol=1e-4)


def test_outcome_sampling_offset_recovers_intercepts():
    X, y, B = simulate(200000)
    rate = np.array([0.1, 1.0, 0.5])
    keep = np.random.default_rng(1).random(len(y)) < rate[y]
    b, _ = fit_mnlogit(X[keep], y[keep], n_out=3, offset=np.log(rate))
    assert np.allclose(b, B, atol=0.06)


def test_scheduled_balance():
    assert scheduled_balance([100000.], [6.], [360], 0)[0] == pytest.approx(100000)
    assert scheduled_balance([100000.], [6.], [360], 360)[0] == pytest.approx(0, abs=1e-6)
    # payment 599.55: after one month 100000 * 1.005 - 599.55
    assert scheduled_balance([100000.], [6.], [360], 1)[0] == pytest.approx(99900.45, abs=0.01)


def tiny_projection(hpi_end=1.0, n_q=8):
    rng = np.random.default_rng(3)
    beta = {k: np.hstack([np.zeros((len(NAMES), 1)), rng.normal(0, .05, (len(NAMES), N_OUT - 1))])
            for k in ("current", "delinquent")}
    for b in beta.values():
        b[0, 1:] = -3
        b[NAMES.index("ltv_gt80"), 3] = 0.5
    lg = L.LGDModel(np.array([-1, 0, 0, .5, 0, 0, 0, 0.]), np.array([-2, 0, 0, .3, 0, 0, 0, 0.]), 0, 0, 0.)
    book = pl.DataFrame({
        "state": ["CA", "TX", "CA"], "orig_q": [8020, 8000, 8020], "upb": [2e5, 1e5, 5e4],
        "rate": [6., 7., 5.], "remaining_months": [340, 200, 9], "mtm_ltv": [85., 50., 20.],
        "dlq": [0, 1, 2], "fico": [700, None, 620], "dti": [40, 30, None], "occupancy": ["P", "I", "S"],
        "purpose": ["P", "C", "N"], "channel": ["R", "B", None], "first_time_buyer": ["Y", None, "N"],
        "n_borrowers": [1, 2, 2], "mi_pct": [25, 0, 0], "orig_term": [360, 360, 180],
        "orig_upb": [2.1e5, 1.5e5, 9e4], "harp": ["N", "N", "N"]})
    hpi = np.tile(np.r_[np.ones(5), np.linspace(1, hpi_end, n_q + 1)[1:]], (2, 1))
    path = MacroPath(["CA", "TX"], 8027, hpi, np.full_like(hpi, 5.), np.full(hpi.shape[1], 6.))
    return project(PDModel(8027, beta, beta, None), lg, book, path, n_q)


def test_probability_is_conserved():
    p = tiny_projection()
    total = p.alive[:, -1] + p.pd.sum(1) + p.prepay.sum(1)
    assert np.allclose(total[:2], 1, atol=1e-5)
    assert total[2] <= 1  # this loan matures inside the horizon
    assert p.alive[2, -1] == 0
    assert (np.diff(p.alive, axis=1) <= 1e-7).all()
    assert (p.loss >= 0).all()


def test_falling_house_prices_raise_losses():
    assert tiny_projection(0.6).loss.sum() > tiny_projection(1.0).loss.sum()


def test_lgd_training_ignores_the_future():
    T = 8027
    d = pl.DataFrame({
        "loan_id": list("abc"), "outcome_q": [T - 10, T - 10, T - 2], "ltv_default": [80., 80., 80.],
        "exit_q": [T - 1, T + 1, T], "liquidated": [True] * 3, "actual_loss": [10., 20., 30.],
        "loss_undisclosed": [False] * 3, "has_defect": [False] * 3, "zb_code": ["09"] * 3})
    t = L.lgd_training(d, T)
    assert t["loan_id"].to_list() == ["a", "b"]
    assert t["liq"].to_list() == [True, False] and t["loss"].to_list() == [10., 0.]


def test_structural_severity_identity():
    champ = L.LGDModel(np.r_[50., np.zeros(7)], np.zeros(8), 0, 0, 0.)  # always liquidates
    m = L.StructuralLGD(champ, cost_ratio=0.2, proceeds_ratio=0.7, mi_ratio=1.0)
    z = np.zeros(3)
    X = L.lgd_design([100., 50., 100.], z, z, z, np.array([0, 0, .25]), np.full(3, 1e5))
    # 1 + 0.2 - 0.7; floored; and with 25% insurance
    assert np.allclose(m.predict(X), [0.5, 0.0, 0.25])


def test_small_groups_are_hidden_from_published_tables():
    d = pl.DataFrame({"actual_defaults": [1, 9, 40, 40], "actual_loss": [12195.1, 5e4, 6012.37, 123456.7], "loss_loans": [1, 9, 2, 10]})
    h = hide_small(d)
    assert h["actual_defaults"].to_list() == [None, None, 40, 40]
    assert h["actual_loss"].to_list() == [None, None, None, 123000.0]
    assert "loss_loans" not in h.columns
