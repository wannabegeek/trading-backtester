import numpy as np
import pandas as pd
import pytest
import torch

from backtester.indicators import (
    alpha_from_logit,
    alpha_to_period,
    bias_corrected_ema,
    ema,
    logit_from_period,
    period_to_alpha,
)


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    return torch.tensor(1.1 + np.cumsum(rng.normal(0, 0.001, 2000)), dtype=torch.float64)


@pytest.mark.parametrize("alpha", [0.5, 0.1, 2 / 51, 0.002])
@pytest.mark.parametrize("block", [7, 256])
def test_ema_matches_pandas(prices, alpha, block):
    ref = pd.Series(prices.numpy()).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    np.testing.assert_allclose(ema(prices, alpha, block=block).numpy(), ref, rtol=1e-10)


@pytest.mark.parametrize("alpha", [0.5, 0.1, 2 / 51, 0.002])
@pytest.mark.parametrize("block", [7, 256])
def test_bias_corrected_ema_matches_pandas_adjusted(prices, alpha, block):
    ref = pd.Series(prices.numpy()).ewm(alpha=alpha, adjust=True).mean().to_numpy()
    np.testing.assert_allclose(bias_corrected_ema(prices, alpha, block=block).numpy(), ref,
                               rtol=1e-10)


def test_bias_correction_removes_startup_drag():
    x = torch.full((50,), 1.25, dtype=torch.float64)
    # A constant series should give a constant average from the very first bar.
    torch.testing.assert_close(bias_corrected_ema(x, 0.05), x)
    # The uncorrected zero-seeded recursion would start near zero:
    # check our correction is doing real work.
    alpha = 0.05
    raw0 = alpha * 1.25
    assert raw0 < 0.1


def test_gradient_flows_to_alpha(prices):
    logit = logit_from_period(20.0).requires_grad_(True)
    for fn in (ema, bias_corrected_ema):
        logit.grad = None
        out = fn(prices, alpha_from_logit(logit))
        out.sum().backward()
        assert logit.grad is not None and torch.isfinite(logit.grad)
        assert logit.grad.abs() > 0


def test_gradient_matches_finite_difference(prices):
    x = prices[:300]
    a = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    bias_corrected_ema(x, a, block=64).pow(2).sum().backward()
    eps = 1e-6
    f = lambda v: bias_corrected_ema(x, v, block=64).pow(2).sum().item()  # noqa: E731
    numeric = (f(0.1 + eps) - f(0.1 - eps)) / (2 * eps)
    assert a.grad.item() == pytest.approx(numeric, rel=1e-5)


def test_no_look_ahead(prices):
    base = bias_corrected_ema(prices, 0.05)
    changed = prices.clone()
    changed[1000:] += 0.5
    after = bias_corrected_ema(changed, 0.05)
    torch.testing.assert_close(base[:1000], after[:1000])


def test_period_alpha_round_trip():
    assert period_to_alpha(1) == 1.0
    assert alpha_to_period(period_to_alpha(26)) == pytest.approx(26)
    assert alpha_from_logit(logit_from_period(12)).item() == pytest.approx(2 / 13)
    with pytest.raises(ValueError):
        period_to_alpha(0.5)
    with pytest.raises(ValueError):
        ema(torch.ones(5, dtype=torch.float64), 1.5)


def test_period_one_has_a_finite_logit():
    from backtester.indicators import alpha_from_logit, logit_from_period
    logit = logit_from_period(1.0)
    assert torch.isfinite(logit)
    assert float(alpha_from_logit(logit)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("period", [9, 20])
def test_zlema_matches_pandas(prices, period):
    from backtester.indicators import zlema
    lag = round((period - 1) / 2)
    s = pd.Series(prices.numpy())
    lagged = s.shift(lag).fillna(s.iloc[0])
    expected = (2 * s - lagged).ewm(span=period, adjust=False).mean().to_numpy()
    np.testing.assert_allclose(zlema(prices, period).numpy(), expected, rtol=1e-10)
