import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quant.data import closes_panel, generate_synthetic, generate_synthetic_universe  # noqa: E402


@pytest.fixture
def crypto_df() -> pd.DataFrame:
    return generate_synthetic(n_bars=1200, interval="1d", market="crypto", seed=1)


@pytest.fixture
def stock_df() -> pd.DataFrame:
    return generate_synthetic(n_bars=1200, interval="1d", market="stock", seed=2)


@pytest.fixture
def stock_panel() -> pd.DataFrame:
    return closes_panel(generate_synthetic_universe(list("ABCDEFG"), n_bars=900, seed=3))
