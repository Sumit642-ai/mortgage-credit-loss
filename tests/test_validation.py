import numpy as np
import pytest

from src import validation as V


def test_auc_and_ks_extremes():
    y = np.array([0, 0, 1, 1])
    assert V.auc(y, [.1, .2, .3, .4]) == 1 and V.ks(y, [.1, .2, .3, .4]) == 1
    assert V.auc(y, [.5] * 4) == 0.5 and V.ks(y, [.5] * 4) == 0


def test_auc_matches_sklearn():
    m = pytest.importorskip("sklearn.metrics")
    r = np.random.default_rng(0)
    y, p = r.random(500) < .2, np.round(r.random(500), 2)
    assert V.auc(y, p) == pytest.approx(m.roc_auc_score(y, p))


def test_jeffreys_direction():
    assert V.jeffreys_pvalue(1000, 50, 0.01) < 0.01  # far more defaults than predicted
    assert V.jeffreys_pvalue(1000, 10, 0.05) > 0.99


def test_psi():
    r = np.random.default_rng(0)
    a = r.normal(size=20000)
    assert V.psi(a, r.normal(size=20000)) < 0.01
    assert V.psi(a, a + 1) > 0.25
