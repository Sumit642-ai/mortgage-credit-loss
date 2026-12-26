import polars as pl
import pytest

from src.load import q_index
from src.macro import FED_FILES, all_series, load_fed_scenario, read_series


def test_series_list():
    s = all_series()
    assert len(s) == len(set(s)) == 5 + 2 * 51
    assert {"CAUR", "CASTHPI", "DCSTHPI"} <= set(s)


def test_quarterly_average_skips_missing(tmp_path):
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "UNRATE.csv").write_text(
        "observation_date,UNRATE\n2006-10-01,4\n2006-11-01,.\n2006-12-01,5\n2007-01-01,6\n")
    assert read_series(tmp_path, "UNRATE").rows() == [(q_index("2006Q4"), 4.5), (q_index("2007Q1"), 6.0)]


def test_unexpected_header_is_refused(tmp_path):
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "UNRATE.csv").write_text("<html>\nerror\n")
    with pytest.raises(ValueError):
        read_series(tmp_path, "UNRATE")


def test_fed_scenario_loader(tmp_path):
    (tmp_path / "fed").mkdir()
    (tmp_path / "fed" / FED_FILES["baseline"]).write_text(
        "Scenario Name,Date,Unemployment rate,Mortgage rate,House Price Index (Level)\n"
        "X,2026 Q2,4.6,6,325.8\nX,2026 Q1,4.6,6.1,324.7\n")
    s = load_fed_scenario(tmp_path, "baseline")
    assert s["q"].to_list() == [q_index("2026Q1"), q_index("2026Q2")]
    assert s["hpi"].to_list() == [324.7, 325.8]
