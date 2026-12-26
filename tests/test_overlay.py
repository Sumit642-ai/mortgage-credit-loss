import numpy as np
import polars as pl
import pytest

from src import overlay as O
from src.lgd import N_FEATURES, LGDModel

MODEL = LGDModel(np.zeros(N_FEATURES), np.zeros(N_FEATURES), 0, 0, 0.0)  # P(liquidation) 0.5, severity 1.0


def loans(n, **kw):
    base = dict(ltv_default=80.0, state="TX", mi_pct=0, occupancy="P", upb=100_000.0, liquidated=True, loss_undisclosed=False,
                actual_loss=50_000.0, exit_q=100, outcome_q=95, assistance_plan=None, disaster_dlq=None)
    return pl.DataFrame({k: [v] * n for k, v in {**base, **kw}.items()}).with_columns(
        pl.col("assistance_plan", "disaster_dlq").cast(pl.String))


def signals(actual, predicted, **kw):
    n = len(actual)
    base = dict(actual_flagged=[0] * n, psi_hpi=[0.0] * n, psi_unemp=[0.0] * n, share_outside=[0.0] * n,
                forbearance_share=[0.0] * n, severity_ratio=[None] * n, liquidation_ratio=[None] * n)
    d = pl.DataFrame({"actual": actual, "predicted": predicted, **{**base, **kw}})
    return O.add_triggers(d.with_columns(pl.col("severity_ratio", "liquidation_ratio").cast(pl.Float64)))


def test_lgd_signals_by_hand():
    s = O.lgd_signals(loans(40), MODEL, 100)
    assert s["severity_ratio"] == pytest.approx(0.5)
    aged = pl.concat([loans(30, outcome_q=90), loans(10, outcome_q=90, exit_q=120)])
    assert O.lgd_signals(aged, MODEL, 100)["liquidation_ratio"] == pytest.approx(0.75 / 0.5)


def test_signals_ignore_the_future():
    now = loans(40)
    later = pl.concat([now, loans(500, exit_q=101, actual_loss=100_000.0), loans(500, outcome_q=101, assistance_plan="F", exit_q=110)])
    assert O.lgd_signals(later, MODEL, 100) == O.lgd_signals(now, MODEL, 100)
    assert O.forbearance_share(later, 100) == O.forbearance_share(now, 100) == 0


def test_defaults_trigger_needs_two_quarters():
    s = signals([None, 200, 100, 200, 200], [None, 100.0, 100.0, 100.0, 100.0])
    assert s["t_defaults"].to_list() == [False, False, False, False, True]


def test_overlay_is_one_without_triggers_and_bounded():
    assert O.multiplier(signals([None, 110, 110], [None, 100.0, 100.0]), 2)["multiplier"] == 1
    s = signals([None, 900, 900], [None, 100.0, 100.0])
    assert O.multiplier(s, 0)["multiplier"] == 1
    assert O.multiplier(s, 2)["m_defaults"] == pytest.approx(9)
    assert O.multiplier(s, 2)["multiplier"] == O.CAP


def test_forbearance_defaults_are_left_out():
    s = signals([None, 300, 300], [None, 100.0, 100.0], actual_flagged=[0, 200, 200], forbearance_share=[0.0, 0.6, 0.6])
    assert O.multiplier(s, 2)["m_defaults"] == pytest.approx(1)
