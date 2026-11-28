import pandas as pd
import pytest

from quant.data import closes_panel, generate_synthetic, generate_synthetic_universe
from quant.tracking import DB_ENV_VAR


@pytest.fixture(autouse=True)
def _isolated_results_db(tmp_path, monkeypatch):
    """모든 테스트의 실행 이력은 임시 DB로만 기록한다 (저장소의 results.db 오염 방지)."""
    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "results_test.db"))


@pytest.fixture
def crypto_df() -> pd.DataFrame:
    return generate_synthetic(n_bars=1200, interval="1d", market="crypto", seed=1)


@pytest.fixture
def stock_df() -> pd.DataFrame:
    return generate_synthetic(n_bars=1200, interval="1d", market="stock", seed=2)


@pytest.fixture
def stock_panel() -> pd.DataFrame:
    return closes_panel(generate_synthetic_universe(list("ABCDEFG"), n_bars=900, seed=3))
