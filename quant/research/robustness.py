"""Backtest diagnostics on synchronous, cost-adjusted simple returns (risk-free rate zero).

All Sharpe ratios are per observation and use the sample standard deviation.
"""

from itertools import combinations
from math import comb
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import logit
from scipy.stats import norm, rankdata


def _integer(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _vector(returns: ArrayLike, minimum: int) -> np.ndarray:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < minimum or not np.isfinite(values).all():
        raise ValueError(f"returns must be a vector of at least {minimum} finite observations")
    return values


def deflated_sharpe_ratio(
    sharpe: float, n_trials: int, n_obs: int, skew: float, kurt: float, sr_variance: float,
) -> float:
    """Probability that the observed Sharpe exceeds the expected best null trial.

    Bailey & López de Prado (2014), "The Deflated Sharpe Ratio", numerical example
    (https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
    DSR = Phi((SR - SR0) sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)*SR²/4)).
    kurt is Pearson kurtosis (normal = 3). sr_variance is the cross-trial
    variance of per-observation Sharpes. n_trials counts independent trials.
    For a single trial the zero-mean null benchmark SR0 is zero.
    """
    _integer(n_trials, "n_trials", 1)
    _integer(n_obs, "n_obs", 2)
    if not np.isfinite([sharpe, skew, kurt, sr_variance]).all() or sr_variance < 0 or kurt < 1:
        raise ValueError("require finite inputs, nonnegative sr_variance and Pearson kurtosis >= 1")
    scale = 1 - skew * sharpe + (kurt - 1) * sharpe**2 / 4
    if scale <= 0:
        raise ValueError("Sharpe sampling variance must be positive")
    benchmark = 0.0
    if n_trials > 1:
        benchmark = np.sqrt(sr_variance) * (
            (1 - np.euler_gamma) * norm.isf(1 / n_trials)
            + np.euler_gamma * norm.isf(1 / (np.e * n_trials))
        )
    return float(norm.cdf((sharpe - benchmark) * np.sqrt((n_obs - 1) / scale)))


def probability_of_backtest_overfitting(
    returns_matrix: pd.DataFrame, n_splits: int = 16,
) -> tuple[float, np.ndarray]:
    """Return (PBO, logits) for all lexicographically ordered CSCV training subsets.

    Bailey, Borwein, López de Prado & Zhu (2017), "The Probability of Backtest
    Overfitting", Algorithm 2.3 and §3.1 (https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).
    Split chronological rows into contiguous blocks (sizes differ by at most one).
    Select the largest training Sharpe (first column breaks ties). In its
    complement, rank the winner from worst to best, averaging tied ranks.
    Each logit uses rank / (number of strategies + 1). PBO counts logits <= 0.
    Every strategy must have a defined Sharpe on every half.
    """
    _integer(n_splits, "n_splits", 2)
    values = returns_matrix.to_numpy(dtype=float)
    n_obs, n_strategies = values.shape
    if n_splits % 2 or n_splits > n_obs or n_obs < 4:
        raise ValueError("CSCV requires an even number of nonempty blocks and at least four observations")
    if n_strategies < 2 or not np.isfinite(values).all():
        raise ValueError("CSCV requires at least two strategies with finite aligned returns")

    # Pool within- and between-block sums of squares, so a half-sample
    # Sharpe costs O(blocks * strategies) regardless of the history length.
    blocks = np.array_split(values, n_splits)
    counts = np.array([len(block) for block in blocks])[:, None]
    means = np.stack([block[0] + (block - block[0]).mean(axis=0) for block in blocks])
    within = np.stack([np.square(block - mean).sum(axis=0) for block, mean in zip(blocks, means)])

    def scores(indices: list[int]) -> np.ndarray:
        sizes = counts[indices]
        count = sizes.sum()
        block_means = means[indices]
        mean = block_means[0] + ((block_means - block_means[0]) * sizes).sum(axis=0) / count
        ss = (within[indices] + sizes * np.square(block_means - mean)).sum(axis=0)
        if count < 2 or (ss == 0).any():
            raise ValueError("every half-sample Sharpe needs two observations and nonzero variance")
        return mean / np.sqrt(ss / (count - 1))

    half = n_splits // 2
    logits = np.empty(comb(n_splits, half))
    # The complement of combination i occurs in reverse lexicographic order.
    # Holding block zero in training visits each complementary pair only once.
    for i, rest in enumerate(combinations(range(1, n_splits), half - 1)):
        train = [0, *rest]
        test = [j for j in range(1, n_splits) if j not in rest]
        ins, oos = scores(train), scores(test)
        logits[i] = logit(rankdata(oos)[ins.argmax()] / (n_strategies + 1))
        logits[-1 - i] = logit(rankdata(ins)[oos.argmax()] / (n_strategies + 1))
    return float(np.mean(logits <= 0)), logits


def sharpe_confidence_interval(
    returns: ArrayLike, alpha: float = 0.05, method: Literal["bootstrap", "analytic"] = "bootstrap",
    *, block_size: int | None = None, n_bootstrap: int = 2000, seed: int = 0,
) -> tuple[float, float]:
    """Two-sided (1-alpha) interval for the per-observation Sharpe.

    Analytic: Lo (2002), "The Statistics of Sharpe Ratios" (doi:10.2469/faj.v58.n4.2453).
    Under IID normal returns the asymptotic SE is sqrt((1 + SR²/2) / T).
    Bootstrap: Politis & Romano (1992), "A Circular Block-Resampling Procedure
    for Stationary Data", pp. 263–270. Sample fixed-length circular blocks with
    replacement up to T observations and take percentile endpoints among draws
    with defined Sharpe. Default block length is ceil(T**(1/3)), capped at T-1.
    """
    values = _vector(returns, 2)
    n = len(values)
    if not 0 < alpha < 1 or np.ptp(values) == 0:
        raise ValueError("require 0 < alpha < 1 and nonconstant returns")
    if method == "analytic":
        sr = values.mean() / values.std(ddof=1)
        margin = norm.isf(alpha / 2) * np.sqrt((1 + sr**2 / 2) / n)
        return float(sr - margin), float(sr + margin)
    if method != "bootstrap":
        raise ValueError("method must be 'bootstrap' or 'analytic'")
    _integer(n_bootstrap, "n_bootstrap", 2)
    _integer(seed, "seed", 0)
    if block_size is None:
        block_size = min(n - 1, int(np.ceil(np.cbrt(n))))
    _integer(block_size, "block_size", 1)
    if block_size >= n:
        raise ValueError("block_size must be smaller than the sample length")
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_size)
    n_blocks = (n + block_size - 1) // block_size
    estimates = []
    for _ in range(n_bootstrap):
        starts = rng.integers(n, size=n_blocks)
        indices = (starts[:, None] + offsets).ravel()[:n] % n
        sample = values[indices]
        if np.ptp(sample) > 0:
            estimates.append(sample.mean() / sample.std(ddof=1))
    if len(estimates) < 2:
        raise ValueError("fewer than two resamples have a defined Sharpe")
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def trade_shuffle_monte_carlo(
    trade_returns: ArrayLike, n_sims: int = 1000, *, seed: int = 0,
) -> pd.DataFrame:
    """One row per uniform permutation without replacement, starting at unit equity.

    Magdon-Ismail & Atiya (2004), "An Analysis of the Maximum Drawdown Risk
    Measure" (https://www.cs.rpi.edu/~magdon/ps/journal/drawdown_RISK04.pdf).
    Use the relative peak-to-trough loss on compounded equity W. Report it
    signed as max_drawdown = min_t(W_t / max_{s<=t} W_s - 1), including W_0.
    total_return = prod(1+r)-1 is identical for every permutation. A -100%
    trade wipes out equity. Each draw uses the same realized net trades.
    """
    values = _vector(trade_returns, 1)
    _integer(n_sims, "n_sims", 1)
    _integer(seed, "seed", 0)
    if np.any(values < -1):
        raise ValueError("simple trade returns must be >= -1")
    rng = np.random.default_rng(seed)
    gross = 1 + values
    mdd = np.empty(n_sims)
    for i in range(n_sims):
        equity = np.r_[1.0, rng.permutation(gross).cumprod()]
        mdd[i] = (equity / np.maximum.accumulate(equity)).min() - 1
    return pd.DataFrame({"total_return": gross.prod() - 1, "max_drawdown": mdd})


def regime_split_metrics(returns: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    """Per-regime sharpe and compounded total_return, in first-observed regime order.

    Sharpe (1994), "The Sharpe Ratio" (https://web.stanford.edu/~wfsharpe/art/sr/sr.htm):
    apply the historical mean / sample SD to each regime's net returns. A
    singleton or constant regime has NaN Sharpe. Compound only that regime's
    observations as prod(1+r)-1. Both Series must cover the same unique labels.
    """
    values = _vector(returns, 1)
    if not returns.index.is_unique or not regimes.index.is_unique or len(returns) != len(regimes):
        raise ValueError("returns and regimes must cover the same unique index")
    labels = regimes.reindex(returns.index)
    if labels.isna().any() or (values < -1).any():
        raise ValueError("each return must be >= -1 and have a matching regime")
    aligned = pd.Series(values, index=returns.index)
    grouped = aligned.groupby(labels, sort=False, observed=True)
    sd = grouped.std()
    sharpe = grouped.mean() / sd.where(sd > 0)
    total = (1 + aligned).groupby(labels, sort=False, observed=True).prod() - 1
    return pd.DataFrame({"sharpe": sharpe, "total_return": total})
