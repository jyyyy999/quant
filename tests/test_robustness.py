from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest

from quant.research.robustness import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    regime_split_metrics,
    sharpe_confidence_interval,
    trade_shuffle_monte_carlo,
)


def test_deflated_sharpe_published_example():
    # Bailey & López de Prado use 250 observations/year in the treasury example.
    args = dict(sharpe=2.5 / np.sqrt(250), n_obs=1250, skew=-3, kurt=10, sr_variance=0.5 / 250)
    assert deflated_sharpe_ratio(n_trials=100, **args) == pytest.approx(0.9004, abs=0.0001)
    assert deflated_sharpe_ratio(n_trials=46, **args) == pytest.approx(0.9505, abs=0.0001)
    assert deflated_sharpe_ratio(0, 1, 30, 0, 3, 0.5) == 0.5


def test_cscv_ranks_match_direct_enumeration_with_uneven_blocks():
    matrix = pd.DataFrame(np.random.default_rng(123).normal(size=(17, 5)))
    blocks = np.array_split(np.arange(len(matrix)), 4)
    expected = []
    for selected in combinations(range(4), 2):
        train = matrix.iloc[np.concatenate([blocks[i] for i in selected])]
        test = matrix.drop(train.index)
        winner = (train.mean() / train.std()).idxmax()
        rank = (test.mean() / test.std()).rank()[winner]
        expected.append(np.log(rank / (6 - rank)))
    pbo, logits = probability_of_backtest_overfitting(matrix, 4)
    np.testing.assert_allclose(logits, expected)
    assert pbo == np.mean(np.array(expected) <= 0)


def test_cscv_tied_oos_rank_counts_median():
    matrix = pd.DataFrame({"a": [0.0, 0.1] * 4, "b": [0.0, 0.1] * 4})
    pbo, logits = probability_of_backtest_overfitting(matrix, 4)
    np.testing.assert_array_equal(logits, np.zeros(6))
    assert pbo == 1


def test_cscv_noise_and_persistent_edge():
    rng = np.random.default_rng(42)
    # One history can deviate substantially from the null expectation.
    noise_pbos = []
    for _ in range(40):
        noise = pd.DataFrame(rng.normal(0, 0.01, size=(240, 12)))
        noise_pbos.append(probability_of_backtest_overfitting(noise, 6)[0])
    assert np.mean(noise_pbos) == pytest.approx(0.5, abs=0.08)
    noise[0] += 0.02
    pbo, logits = probability_of_backtest_overfitting(noise)
    assert len(logits) == comb(16, 8)
    np.testing.assert_allclose(logits, np.log(12))
    assert pbo == 0


def test_analytic_sharpe_normal_interval():
    # Mean = sample standard deviation = 0.1, so SR=1 and SE=sqrt(1.5/3).
    interval = sharpe_confidence_interval([0, 0.1, 0.2], method="analytic")
    margin = 1.95996398454 * np.sqrt(0.5)
    assert interval == pytest.approx((1 - margin, 1 + margin))


def test_block_bootstrap_preserves_alternating_returns_within_pairs():
    returns = np.tile([-0.01, 0.01], 20)
    # Every two-observation circular block has mean zero.
    assert sharpe_confidence_interval(returns, block_size=2) == pytest.approx((0, 0))
    low, high = sharpe_confidence_interval(returns, block_size=1, n_bootstrap=256)
    assert low < 0 < high
    assert (low, high) == sharpe_confidence_interval(returns, block_size=1, n_bootstrap=256)


def test_trade_shuffle_known_permutation_distribution():
    trades = pd.Series([-0.2, 0.25, -0.2])
    result = trade_shuffle_monte_carlo(trades, 128)
    # Adjacent losses compound to -36%, separated losses to -20%.
    np.testing.assert_allclose(result["total_return"], -0.2)
    assert set(result["max_drawdown"].round(12)) == {-0.36, -0.2}
    pd.testing.assert_frame_equal(result, trade_shuffle_monte_carlo(trades, 128))
    pd.testing.assert_series_equal(trades, pd.Series([-0.2, 0.25, -0.2]))
    wipeout = trade_shuffle_monte_carlo([0.5, -1], 8)
    np.testing.assert_array_equal(wipeout, np.full((8, 2), -1))


def test_regimes_align_and_compound_disjoint_observations():
    dates = pd.date_range("2020-01-01", periods=5)
    returns = pd.Series([0.1, -0.2, 0.3, -0.2, 0], index=dates)
    regimes = pd.Series(["up", "down", "up", "down", "flat"], index=dates, name="regime")
    actual = regime_split_metrics(returns, regimes.iloc[::-1])
    expected = pd.DataFrame(
        {"sharpe": [np.sqrt(2), np.nan, np.nan], "total_return": [0.43, -0.36, 0.0]},
        index=pd.Index(["up", "down", "flat"], name="regime"),
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(("function", "args"), [
    (deflated_sharpe_ratio, (1, 1, 1, 0, 3, 0)),
    (deflated_sharpe_ratio, (0, 3, 20, 0, 3, -1)),
    (probability_of_backtest_overfitting, (pd.DataFrame(np.zeros((8, 2))), 4)),
    (probability_of_backtest_overfitting, (pd.DataFrame(np.ones((8, 2))), 3)),
    (sharpe_confidence_interval, ([0.1, 0.1],)),
    (sharpe_confidence_interval, ([np.nan, 1],)),
    (trade_shuffle_monte_carlo, ([-1.1],)),
    (regime_split_metrics, (pd.Series([0.1], index=["a"]), pd.Series([1], index=["b"]))),
])
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)
