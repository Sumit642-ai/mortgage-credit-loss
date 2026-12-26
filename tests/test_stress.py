import numpy as np
import polars as pl
import pytest

from src import stress as S
from src.macro import FED_FILES


def world(T):
    q = np.arange(T - 80, T + 1)
    g = np.cumsum(0.01 + 0.01 * np.sin(q / 5))
    u = 5 + np.sin(q / 7)
    f = lambda s, b: pl.DataFrame({"state": s, "q": q, "hpi": 100 * np.exp(b * g), "unemp": 1 + b * u, "mortgage_rate": 6.0})
    return pl.concat([f("CA", 2.0), f("US", 1.0)])


def test_betas_recovered():
    b = S.state_betas(world(8103), 8103)
    assert b["state"].to_list() == ["CA", "US"]
    assert np.allclose(b["beta_hpi"], [2, 1]) and np.allclose(b["beta_unemp"], [2, 1])


def test_fed_path_uses_beta_and_checks_dates(tmp_path):
    (tmp_path / "fed").mkdir()
    head = "Scenario Name,Date,Unemployment rate,Mortgage rate,House Price Index (Level)\n"
    (tmp_path / "fed" / FED_FILES["historic"]).write_text(head + "A,2025 Q4,4,6,100\n")
    (tmp_path / "fed" / FED_FILES["baseline"]).write_text(head + "X,2026 Q1,6,5,90\n")
    p = S.fed_path(tmp_path, world(8103), 8103, "baseline")
    assert np.allclose(p.hpi[:, 5] / p.hpi[:, 4], [0.81, 0.9])
    assert np.allclose(p.unemp[:, 5] - p.unemp[:, 4], [4, 2])
    with pytest.raises(ValueError):
        S.fed_path(tmp_path, world(8103), 8102, "baseline")
