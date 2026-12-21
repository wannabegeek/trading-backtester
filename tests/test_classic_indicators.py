import numpy as np
import pandas as pd
import pytest
import torch

from backtester.indicators import (
    atr,
    bollinger,
    donchian,
    ema,
    macd,
    rolling_std,
    rsi,
    sma,
    true_range,
)


def prices(n=500, seed=0):
    rng = np.random.default_rng(seed)
    close = 1.1 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    high = close * (1 + rng.uniform(0, 0.002, n))
    low = close * (1 - rng.uniform(0, 0.002, n))
    return close, high, low


def t(a):
    return torch.tensor(a, dtype=torch.float64)


def close_to(got, want):
    np.testing.assert_allclose(got.detach().numpy(), np.asarray(want), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("w", [1, 5, 20])
def test_sma_and_std_match_pandas(w):
    c, _, _ = prices()
    s = pd.Series(c)
    close_to(sma(t(c), w), s.rolling(w, min_periods=1).mean())
    close_to(rolling_std(t(c), w), s.rolling(w, min_periods=1).std().fillna(0.0))


def test_bollinger_bands():
    c, _, _ = prices()
    lo, mid, hi = bollinger(t(c), 20, 2.5)
    s = pd.Series(c)
    sd = s.rolling(20, min_periods=1).std().fillna(0.0)
    close_to(mid, s.rolling(20, min_periods=1).mean())
    close_to(hi - mid, 2.5 * sd)
    close_to(mid - lo, 2.5 * sd)


def test_donchian_matches_pandas():
    _, h, lo = prices()
    lower, upper = donchian(t(h), t(lo), 20)
    close_to(upper, pd.Series(h).rolling(20, min_periods=1).max())
    close_to(lower, pd.Series(lo).rolling(20, min_periods=1).min())


def pandas_rsi(c, n):
    d = pd.Series(c).diff().fillna(0.0)
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / loss)


@pytest.mark.parametrize("n", [2, 14, 30])
def test_rsi_matches_pandas_wilder(n):
    c, _, _ = prices()
    r = rsi(t(c), n)
    want = pandas_rsi(c, n)
    close_to(r[1:], want[1:])     # pandas gives NaN on the first bar (0/0)
    assert float(r[0]) == 50.0    # no change yet: neutral


def test_rsi_bounds_and_direction():
    up = t(np.linspace(1, 2, 100))
    assert float(rsi(up, 14)[-1]) == pytest.approx(100.0)
    assert float(rsi(up.flip(0), 14)[-1]) == pytest.approx(0.0)


def test_rsi_is_differentiable_in_its_period():
    c, _, _ = prices()
    period = torch.tensor(14.0, dtype=torch.float64, requires_grad=True)
    rsi(t(c), period)[-50:].sum().backward()
    assert period.grad is not None and torch.isfinite(period.grad)


def test_macd_matches_pandas():
    c, _, _ = prices()
    line, sig, hist = macd(t(c), 12, 26, 9)
    s = pd.Series(c)
    want = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    close_to(line, want)
    close_to(sig, want.ewm(span=9, adjust=False).mean())
    close_to(hist, line - sig)


def test_true_range_and_atr():
    c, h, lo = prices()
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - lo, np.maximum(abs(h - prev), abs(lo - prev)))
    close_to(true_range(t(h), t(lo), t(c)), tr)
    close_to(atr(t(h), t(lo), t(c), 14), pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean())


def test_wilder_is_an_ema_with_alpha_one_over_n():
    c, _, _ = prices()
    from backtester.indicators import wilder
    close_to(wilder(t(c), 10), ema(t(c), 0.1))
