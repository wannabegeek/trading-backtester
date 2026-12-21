import pytest

from backtester import validate
from backtester.config import load_settings
from backtester.data.resample import resample
from backtester.data.schema import Timeframe
from backtester.data.store import BarStore
from tests.test_dashboard import synthetic_hourly


@pytest.fixture(scope="module")
def settings_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    toml = root / "settings.toml"
    toml.write_text(f'[data]\nroot = "{root / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2021-07-01T00:00:00Z"\n'
                    f'access_log = "{root / "data" / "holdout.jsonl"}"\n')
    store = BarStore(load_settings(toml).data_root)
    hourly = synthetic_hourly()
    store.write(hourly)
    store.write(resample(hourly, Timeframe.H4))
    store.write(resample(hourly, Timeframe.D1))
    return toml


@pytest.fixture
def captured(monkeypatch, settings_file):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(settings_file))
    calls = []

    def fake(market, space, costs, **kwargs):
        calls.append((space, kwargs))
        raise RuntimeError("stop here")

    monkeypatch.setattr(validate, "walk_forward", fake)
    return calls


def run(timeframe, *extra, strategy="kangaroo_tail"):
    return validate.main(["EURUSD", timeframe, "--strategy", strategy, "--trials", "3",
                          "--random-runs", "2", "--no-track", *extra])


def test_cli_sets_bars_per_day_and_defaults(captured):
    run("4h")
    space, kw = captured[-1]
    assert space.bars_per_day == 6 and kw["min_trades"] == 5 and kw["validate_years"] == 1.0
    run("1d")
    space, kw = captured[-1]
    assert space.bars_per_day == 1 and kw["validate_years"] == 2.0
    run("1h")
    assert captured[-1][0].bars_per_day == 24


def test_cli_explicit_settings_win(captured):
    run("4h", "--space", "bars_per_day=3", "--min-trades", "7", "--validate-years", "0.5")
    space, kw = captured[-1]
    assert space.bars_per_day == 3 and kw["min_trades"] == 7 and kw["validate_years"] == 0.5


def test_cli_non_pattern_defaults_unchanged(captured):
    for tf in ("4h", "1d"):
        run(tf, strategy="macd")
        assert captured[-1][1]["min_trades"] == 10 and captured[-1][1]["validate_years"] == 1.0


def test_rare_patterns_fail_with_a_clear_message(settings_file, monkeypatch, capsys):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(settings_file))
    code = run("4h", "--min-trades", "100000", "--train-years", "1",
               "--validate-years", "0.5")
    assert code == 1 and "min_trades" in capsys.readouterr().err
