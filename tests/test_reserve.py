import numpy as np
import polars as pl

from src import reserve as R
from src.ecl import MacroPath


def macro(T=8027):
    q = np.arange(T - 100, T + 1)
    return pl.DataFrame({"state": ["CA"] * len(q), "q": q, "hpi": 100 * 1.01 ** (q - q[0]),
                         "unemp": np.full(len(q), 6.0), "mortgage_rate": np.full(len(q), 5.0)})


def test_reversion_reaches_long_run_average():
    p = MacroPath(["CA"], 8027, np.full((1, 13), 200.), np.full((1, 13), 9.), np.full(13, 5.))
    e = R.extend(p, macro())
    assert e.hpi.shape[1] == e.unemp.shape[1] == len(e.mortgage) == R.LIFE_Q + 5
    assert (e.hpi[0, :13] == 200).all()
    assert np.allclose(e.unemp[0, 13:17], [8.25, 7.5, 6.75, 6.0])  # straight line
    assert np.isclose(e.hpi[0, -1] / e.hpi[0, -2], 1.01)


def test_downside_scenario_hits_its_targets():
    p = MacroPath(["CA"], 8027, np.full((1, 13), 200.), np.full((1, 13), 5.), np.full(13, 5.))
    d = R.scenario(p, p, "downside")
    assert np.isclose(d.hpi[0, -1], 160) and np.isclose(d.unemp[0, -1], 9)
    assert (d.hpi[0, :5] == 200).all()  # history is untouched


def test_weights_sum_to_one():
    assert np.isclose(sum(R.WEIGHTS.values()), 1)
