"""H2 liquidity sweep 이벤트 스터디. 정의·기준은 h2_liquidity_sweep.md(사전 등록)를 그대로 따른다.

루트에서 `python -m research.hypotheses.h2_sweep` 로 한 번 실행한다. 결과 표(markdown)를 표준출력에 쓴다.

룩어헤드 규약: 신호 봉 s의 sweep·돌파 판정, 직전 20봉 극값, ATR, 손절가는 봉 s 종가까지의 데이터만 쓴다
(rolling 후 shift(1), 인과적 ewm). 진입가 open[s+1]과 그 이후 가격은 손익 계산에만 쓴다.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from quant import data as qd
from quant.indicators import atr
from quant.metrics import compute_metrics
from quant.research.robustness import deflated_sharpe_ratio

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
START = "2021-01-01"
END = "2026-12-01"                     # 미포함: 2026-11-30 마지막 봉까지
LAST_DAY = "2026-11-30"
BAR = pd.Timedelta(minutes=15)
WINDOW = 20
ATR_PERIOD = 14
COST_1X = (5.0 + 3.0) / 1e4            # 편도 수수료 5bps + 슬리피지 3bps
COST_MULTS = (1.0, 2.0)
STOP_BUFFER = 1e-4                     # 반대쪽 극값에서 1bp 바깥
STOP_ATR = {"a": 0.0, "b": 0.5, "c": 1.0}
REWARD_RISK = 2.0
MAX_HOLD = 192
WHIPSAW_BARS = 8
HORIZONS = (1, 4, 16, 96)
N_TRIALS = len(SYMBOLS) * len(HORIZONS)
SHARPE_2X_MIN = 0.5
DSR_MIN = 0.95
N_BOOTSTRAP = 10_000
SEED = 0
PPY = 365.0


# ---------------------------------------------------------------------------
# 신호 (봉 s 종가까지의 데이터만 사용)
# ---------------------------------------------------------------------------
def prior_extremes(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """직전 window봉(현재 봉 제외)의 최저가·최고가. 처음 window봉은 NaN."""
    return pd.DataFrame({
        "prior_low": df["low"].rolling(window).min().shift(1),
        "prior_high": df["high"].rolling(window).max().shift(1),
    }, index=df.index)


def sweep_flags(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """저점 sweep: low < prior_low 이고 close > prior_low. 고점 sweep은 대칭. 부등호는 엄격."""
    ext = prior_extremes(df, window)
    return pd.DataFrame({
        "low_sweep": (df["low"] < ext["prior_low"]) & (df["close"] > ext["prior_low"]),
        "high_sweep": (df["high"] > ext["prior_high"]) & (df["close"] < ext["prior_high"]),
    }, index=df.index)


def sweep_direction(df: pd.DataFrame, window: int = WINDOW) -> pd.Series:
    """반전 진입 방향: 저점 sweep → +1(롱), 고점 sweep → −1(숏), 없거나 양쪽 동시 → 0."""
    f = sweep_flags(df, window)
    out = np.where(f["low_sweep"] & ~f["high_sweep"], 1, np.where(f["high_sweep"] & ~f["low_sweep"], -1, 0))
    return pd.Series(out.astype(np.int8), index=df.index)


def breakout_direction(df: pd.DataFrame, window: int = WINDOW) -> pd.Series:
    """종가가 직전 window봉 최고가 상향 돌파 → +1, 최저가 하향 이탈 → −1 (고가·저가가 아니라 종가 기준)."""
    ext = prior_extremes(df, window)
    out = np.where(df["close"] > ext["prior_high"], 1, np.where(df["close"] < ext["prior_low"], -1, 0))
    return pd.Series(out.astype(np.int8), index=df.index)


def stop_levels(df: pd.DataFrame, atr_mult: float, window: int = WINDOW) -> pd.DataFrame:
    """롱 손절 = prior_low×(1−1bp) − k×ATR14, 숏 손절 = prior_high×(1+1bp) + k×ATR14 (신호 봉 기준)."""
    ext = prior_extremes(df, window)
    a = atr(df, ATR_PERIOD)
    return pd.DataFrame({
        "long_stop": ext["prior_low"] * (1 - STOP_BUFFER) - atr_mult * a,
        "short_stop": ext["prior_high"] * (1 + STOP_BUFFER) + atr_mult * a,
    }, index=df.index)


# ---------------------------------------------------------------------------
# 거래 생성
# ---------------------------------------------------------------------------
TRADE_COLUMNS = ["side", "s", "e", "j", "entry_price", "exit_price", "exit_type", "stop", "target", "risk", "whipsaw"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=TRADE_COLUMNS)
    return out.astype({"side": int, "s": int, "e": int, "j": int})


def breakout_trades(df: pd.DataFrame, atr_mult: float) -> tuple[pd.DataFrame, int]:
    """질문 A: 20봉 종가 돌파 진입, 손절·익절(1:2)·192봉 시간 청산. (거래 목록, 진입가가 손절 바깥이라 건너뛴 수)."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    direction = breakout_direction(df).to_numpy()
    stops = stop_levels(df, atr_mult)
    long_stop, short_stop = stops["long_stop"].to_numpy(), stops["short_stop"].to_numpy()
    idx = np.arange(n)
    cand = np.flatnonzero((direction != 0) & (idx >= WINDOW) & (idx <= n - (MAX_HOLD + WHIPSAW_BARS + 1)))
    rows, skipped, last_exit = [], 0, -1
    for s in cand:
        if s <= last_exit:  # 보유 중(진입 봉~청산 봉) 신호는 무시
            continue
        d = int(direction[s])
        e = s + 1
        entry = o[e]
        stop = long_stop[s] if d > 0 else short_stop[s]
        risk_abs = d * (entry - stop)
        if not risk_abs > 0:  # 진입 시가가 이미 손절가 바깥 (NaN 포함)
            skipped += 1
            continue
        target = entry + d * REWARD_RISK * risk_abs
        seg = slice(e, e + MAX_HOLD)
        stop_hit = (l[seg] <= stop) if d > 0 else (h[seg] >= stop)
        target_hit = (h[seg] >= target) if d > 0 else (l[seg] <= target)
        first_stop = int(stop_hit.argmax()) if stop_hit.any() else MAX_HOLD
        first_target = int(target_hit.argmax()) if target_hit.any() else MAX_HOLD
        whipsaw = np.nan
        if first_stop < MAX_HOLD and first_stop <= first_target:  # 같은 봉이면 손절 우선
            j = e + first_stop
            exit_price, exit_type = stop, "stop"
            if j > e and d * (o[j] - stop) <= 0:  # 시가부터 손절 바깥: 갭 손실
                exit_price = o[j]
            whipsaw = bool((d * (c[j:j + WHIPSAW_BARS + 1] - stop) > 0).any())
        elif first_target < MAX_HOLD:
            j = e + first_target
            exit_price, exit_type = target, "target"
        else:
            j = e + MAX_HOLD - 1
            exit_price, exit_type = c[j], "time"
        rows.append({"side": d, "s": s, "e": e, "j": j, "entry_price": entry, "exit_price": exit_price,
                     "exit_type": exit_type, "stop": stop, "target": target, "risk": risk_abs / entry,
                     "whipsaw": whipsaw})
        last_exit = j
    return _frame(rows), skipped


def sweep_trades(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """질문 B: sweep 다음 봉 시가에 반대 방향 진입, horizon봉 보유 후 봉 e+horizon−1 종가 청산. 겹침 없음."""
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    n = len(df)
    direction = sweep_direction(df).to_numpy()
    idx = np.arange(n)
    cand = np.flatnonzero((direction != 0) & (idx >= WINDOW) & (idx <= n - 1 - horizon))
    rows, last_exit = [], -1
    for s in cand:
        if s <= last_exit:  # 보유 중 발생한 sweep은 무시
            continue
        e, j = s + 1, s + horizon
        rows.append({"side": int(direction[s]), "s": s, "e": e, "j": j, "entry_price": o[e], "exit_price": c[j],
                     "exit_type": "time", "stop": np.nan, "target": np.nan, "risk": np.nan, "whipsaw": np.nan})
        last_exit = j
    return _frame(rows)


def random_trades(df: pd.DataFrame, horizon: int, n_long: int, n_short: int,
                  rng: np.random.Generator) -> pd.DataFrame:
    """비교군: 대상 신호 봉에서 n_long+n_short개 비복원 균등 추출, 방향은 같은 롱/숏 수를 무작위 배정. 겹침 허용."""
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    eligible = np.arange(WINDOW, len(df) - horizon)
    signals = rng.choice(eligible, size=n_long + n_short, replace=False)
    sides = rng.permutation(np.r_[np.ones(n_long, int), -np.ones(n_short, int)])
    order = np.argsort(signals, kind="stable")
    signals, sides = signals[order], sides[order]
    e, j = signals + 1, signals + horizon
    return _frame([{"side": int(d), "s": int(s), "e": int(a), "j": int(b), "entry_price": o[a], "exit_price": c[b],
                    "exit_type": "time", "stop": np.nan, "target": np.nan, "risk": np.nan, "whipsaw": np.nan}
                   for d, s, a, b in zip(sides, signals, e, j)])


# ---------------------------------------------------------------------------
# 손익 (비용·펀딩)
# ---------------------------------------------------------------------------
def _utc_ns(index: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(index).tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)


def check_funding_coverage(funding: pd.Series, index: pd.DatetimeIndex) -> None:
    """펀딩 데이터가 첫 봉 시가부터 마지막 봉 종가까지 덮지 않으면 오류 (0으로 채우지 않는다)."""
    if funding.empty or funding.index[0] > index[0] or funding.index[-1] < index[-1] + BAR:
        raise ValueError(f"펀딩 데이터가 봉 구간 {index[0]} ~ {index[-1] + BAR}을 덮지 않습니다")


def funding_between(funding: pd.Series, start: pd.DatetimeIndex, end: pd.DatetimeIndex) -> np.ndarray:
    """정산 시각 τ가 start < τ ≤ end 인 funding_rate의 합 (거래별)."""
    times = _utc_ns(funding.index)
    cum = np.r_[0.0, np.cumsum(funding.to_numpy(float))]
    lo = np.searchsorted(times, _utc_ns(start), side="right")
    hi = np.searchsorted(times, _utc_ns(end), side="right")
    return cum[hi] - cum[lo]


def _settlement_bars(funding: pd.Series, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """정산마다 (open_time[k] < τ ≤ open_time[k]+15분 인 봉 k, 그런 봉이 있는지)."""
    opens = _utc_ns(index)
    times = _utc_ns(funding.index)
    k = np.searchsorted(opens, times, side="left") - 1          # open_time[k] < τ 인 마지막 봉
    ok = (k >= 0) & (times <= opens[np.clip(k, 0, None)] + BAR.value)
    return k, ok


def funding_per_bar(funding: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """정산 시각 τ가 (open_time[k], open_time[k]+15분]인 봉 k에 합산. 결측 봉 구간의 정산은 어느 봉에도 없다."""
    k, ok = _settlement_bars(funding, index)
    return np.bincount(k[ok], weights=funding.to_numpy(float)[ok], minlength=len(index))[:len(index)]


def unassigned_settlements(funding: pd.Series, index: pd.DatetimeIndex) -> int:
    """첫 봉 시가 ~ 마지막 봉 종가 사이 정산 중 어느 봉 구간에도 들지 않는(결측 봉 구간) 수."""
    inside = funding[(funding.index > index[0]) & (funding.index <= index[-1] + BAR)]
    return int((~_settlement_bars(inside, index)[1]).sum())


def add_returns(trades: pd.DataFrame, df: pd.DataFrame, funding: pd.Series) -> pd.DataFrame:
    """총수익률, 펀딩, 비용 1배·2배 순수익률(과 손절 거리가 있으면 R)을 붙인다."""
    out = trades.copy()
    t = df.index
    out["entry_time"] = t[out["e"].to_numpy()]
    out["exit_bar_time"] = t[out["j"].to_numpy()]
    side = out["side"].to_numpy(float)
    out["gross"] = side * (out["exit_price"] / out["entry_price"] - 1)
    out["funding"] = side * funding_between(funding, pd.DatetimeIndex(out["entry_time"]),
                                            pd.DatetimeIndex(out["exit_bar_time"]) + BAR)
    for m in COST_MULTS:
        tag = f"{m:g}x"
        out[f"net_{tag}"] = out["gross"] - 2 * COST_1X * m - out["funding"]
        out[f"R_{tag}"] = out[f"net_{tag}"] / out["risk"]
    out["year"] = pd.DatetimeIndex(out["entry_time"]).year
    return out


def bar_returns(trades: pd.DataFrame, df: pd.DataFrame, funding_bar: np.ndarray, cost: float) -> pd.Series:
    """거래를 봉 단위 순수익률로 펼친다 (명목 1배 유지, 비용은 진입·청산 봉, 펀딩은 보유 봉)."""
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    cc = np.r_[0.0, c[1:] / c[:-1] - 1]
    r = np.zeros(len(df))
    for d, e, j, x in trades[["side", "e", "j", "exit_price"]].itertuples(index=False):
        if j == e:
            r[e] += d * (x / o[e] - 1) - 2 * cost
        else:
            r[e] += d * (c[e] / o[e] - 1) - cost
            r[e + 1:j] += d * cc[e + 1:j]
            r[j] += d * (x / c[j - 1] - 1) - cost
        r[e:j + 1] -= d * funding_bar[e:j + 1]
    return pd.Series(r, index=df.index)


def daily_returns(bar: pd.Series, first_day: str = START, last_day: str = LAST_DAY) -> pd.Series:
    """UTC 날짜별 봉 수익률의 복리. 기간 안 모든 달력일(포지션 없는 날 0)."""
    days = pd.date_range(first_day, last_day, freq="D", tz="UTC")
    daily = (1 + bar).groupby(bar.index.floor("D")).prod() - 1
    return daily.reindex(days, fill_value=0.0)


def max_drawdown(bar: pd.Series) -> float:
    return float(compute_metrics(bar, PPY)["max_drawdown"])


def pooled_bars(bars: list[pd.Series]) -> pd.Series:
    """종목별 봉 수익률을 시각 합집합으로 맞춰(없으면 0) 동일가중 평균."""
    return pd.concat(bars, axis=1).fillna(0.0).mean(axis=1)


# ---------------------------------------------------------------------------
# 달력일 원형 블록 부트스트랩
# ---------------------------------------------------------------------------
class DayBootstrap:
    """같은 리샘플 날짜 인덱스를 모든 통계량이 공유한다 (Politis & Romano 1992 원형 블록)."""

    def __init__(self, first_day: str = START, last_day: str = LAST_DAY, n_boot: int = N_BOOTSTRAP,
                 seed: int = SEED, block: int | None = None):
        self.days = pd.date_range(first_day, last_day, freq="D", tz="UTC")
        n = len(self.days)
        self.block = block or int(math.ceil(n ** (1 / 3)))
        rng = np.random.default_rng(seed)
        n_blocks = -(-n // self.block)
        starts = rng.integers(n, size=(n_boot, n_blocks))
        self.idx = ((starts[:, :, None] + np.arange(self.block)).reshape(n_boot, -1)[:, :n] % n).astype(np.int32)

    def day_pos(self, times: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        pos = (pd.DatetimeIndex(times).floor("D") - self.days[0]) // pd.Timedelta(days=1)
        pos = np.asarray(pos, dtype=np.int64)
        if (pos < 0).any() or (pos >= len(self.days)).any():
            raise ValueError("거래 날짜가 부트스트랩 기간 밖입니다")
        return pos

    def means(self, times: pd.Series, values: pd.Series) -> np.ndarray:
        """리샘플별 거래당 평균 (뽑힌 날짜들의 합 / 거래 수 합)."""
        pos = self.day_pos(times)
        n = len(self.days)
        s = np.bincount(pos, weights=np.asarray(values, float), minlength=n)
        k = np.bincount(pos, minlength=n).astype(float)
        out = np.empty(len(self.idx))
        for a in range(0, len(self.idx), 1000):
            ix = self.idx[a:a + 1000]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[a:a + 1000] = s[ix].sum(axis=1) / k[ix].sum(axis=1)
        return out


def ci(dist: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanquantile(dist, [0.025, 0.975])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------
def expectation_label(point: float, low: float) -> str:
    """질문 A의 비용 2배 기대값 판정 문구 (사전 등록 4.4)."""
    if low > 0:
        return "비용 2배 양의 기대값"
    if point > 0:
        return "양수이나 유의하지 않음"
    return "양의 기대값 아님"


def per_obs_sharpe(r: pd.Series) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else math.nan


def cell_dsr(daily_1x: dict, sr_variance: float) -> dict:
    """셀별 DSR (비용 1배 일간 Sharpe, n_trials = 12)."""
    out = {}
    for key, r in daily_1x.items():
        out[key] = deflated_sharpe_ratio(per_obs_sharpe(r), N_TRIALS, len(r), float(skew(r)),
                                         float(kurtosis(r, fisher=False)), sr_variance)
    return out


def cell_passes(sharpe_2x: float, dsr: float) -> bool:
    return bool(sharpe_2x > SHARPE_2X_MIN and dsr > DSR_MIN)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def pct(x: float, digits: int = 3) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{100 * x:.{digits}f}%"


def num(x: float, digits: int = 3) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def load(symbol: str) -> tuple[pd.DataFrame, pd.Series]:
    df = qd.load_binance(symbol, "15m", "futures", start=START, end=END)
    funding = qd.load_binance_funding(symbol)["funding_rate"]
    if not df.index.is_monotonic_increasing or df.index.duplicated().any():
        raise ValueError(f"{symbol}: 봉 인덱스가 정렬·고유하지 않습니다")
    check_funding_coverage(funding, df.index)
    return df, funding


def data_summary(symbol: str, df: pd.DataFrame, funding: pd.Series) -> list:
    gaps = df.index.to_series().diff().dropna()
    gaps = gaps[gaps > BAR]
    missing = int(((gaps / BAR) - 1).sum())
    unassigned = unassigned_settlements(funding, df.index)
    longest = gaps.max() if len(gaps) else pd.Timedelta(0)
    return [symbol, len(df), str(df.index[0]), str(df.index[-1]), len(gaps), missing, str(longest), unassigned]


def group_rows_a(trades: pd.DataFrame, key: str | None) -> list[list]:
    rows = []
    groups = [("전체", trades)] if key is None else list(trades.groupby(key))
    for name, g in groups:
        stops = g[g["exit_type"] == "stop"]
        rows.append([name, len(g), pct((g["exit_type"] == "stop").mean(), 1),
                     pct(stops["whipsaw"].astype(float).mean(), 1) if len(stops) else "nan",
                     num(g["R_1x"].mean()), pct(g["net_1x"].mean()), pct((g["net_1x"] > 0).mean(), 1),
                     num(g["R_2x"].mean()), pct(g["net_2x"].mean())])
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(cp949)에서도 표가 깨지지 않게
    boot = DayBootstrap()
    data = {s: load(s) for s in SYMBOLS}
    print("# H2 liquidity sweep 실행 출력\n")
    print(f"비용 1배 편도 {COST_1X * 1e4:g}bps (왕복 {2 * COST_1X * 1e4:g}bps), 2배 편도 {2 * COST_1X * 1e4:g}bps. "
          f"부트스트랩: 달력일 {len(boot.days)}일, 블록 {boot.block}일, {len(boot.idx)}회, seed {SEED}.\n")
    print("## 데이터\n")
    print(table(["종목", "봉 수", "첫 봉", "마지막 봉", "결측 구간 수", "결측 봉 수", "최장 결측",
                 "봉에 배정 안 된 정산 수"], [data_summary(s, *data[s]) for s in SYMBOLS]))
    fbar = {s: funding_per_bar(data[s][1], data[s][0].index) for s in SYMBOLS}

    # ---------------- 질문 A ----------------
    print("\n## 질문 A — 손절 위치\n")
    a_trades, a_skipped, a_dist = {}, {}, {}
    for m, k in STOP_ATR.items():
        parts = []
        a_skipped[m] = {}
        for s in SYMBOLS:
            df, funding = data[s]
            tr, skipped = breakout_trades(df, k)
            a_skipped[m][s] = skipped
            parts.append(add_returns(tr, df, funding).assign(symbol=s))
        a_trades[m] = pd.concat(parts, ignore_index=True)
        t = a_trades[m]
        a_dist[m] = {col: boot.means(t["entry_time"], t[col]) for col in ("R_1x", "net_1x", "R_2x", "net_2x")}

    header_a = ["그룹", "거래 수", "손절 비율", "털린 비율", "기대값 R", "기대값 %", "승률", "비용2배 R", "비용2배 %"]
    rows = []
    for m in STOP_ATR:
        t = a_trades[m]
        bars1 = [bar_returns(t[t["symbol"] == s], data[s][0], fbar[s], COST_1X) for s in SYMBOLS]
        bars2 = [bar_returns(t[t["symbol"] == s], data[s][0], fbar[s], 2 * COST_1X) for s in SYMBOLS]
        exits = t["exit_type"].value_counts(normalize=True)
        rows.append([m, len(t), sum(a_skipped[m].values()), pct(exits.get("stop", 0), 1),
                     pct(exits.get("target", 0), 1), pct(exits.get("time", 0), 1),
                     pct(t.loc[t["exit_type"] == "stop", "whipsaw"].astype(float).mean(), 1),
                     num(t["R_1x"].mean()), f"[{num(ci(a_dist[m]['R_1x'])[0])}, {num(ci(a_dist[m]['R_1x'])[1])}]",
                     pct(t["net_1x"].mean()), pct((t["net_1x"] > 0).mean(), 1),
                     pct(max_drawdown(pooled_bars(bars1)), 1), pct(max_drawdown(pooled_bars(bars2)), 1),
                     " / ".join(pct(max_drawdown(b), 1) for b in bars1)])
    print("### 방식별 요약 (전체, 비용 1배)\n")
    print(table(["방식", "거래 수", "건너뜀(D≤0)", "손절", "익절", "시간 청산", "털린 비율", "기대값 R", "R 95% CI",
                 "기대값 %", "승률", "MDD 전체", "MDD 전체(2배)", "MDD BTC / ETH / SOL"], rows))

    print("\n### 비용 2배 기대값 (전체)\n")
    rows = []
    for m in STOP_ATR:
        t = a_trades[m]
        lo, hi = ci(a_dist[m]["net_2x"])
        rlo, rhi = ci(a_dist[m]["R_2x"])
        rows.append([m, pct(t["net_2x"].mean()), f"[{pct(lo)}, {pct(hi)}]", num(t["R_2x"].mean()),
                     f"[{num(rlo)}, {num(rhi)}]", expectation_label(t["net_2x"].mean(), lo)])
    print(table(["방식", "비용2배 기대값 %", "95% CI", "비용2배 R", "95% CI", "판정"], rows))

    print("\n### 손절 방식 간 차이 (전체, 비용 1배, 달력일 블록 부트스트랩)\n")
    rows = []
    for x, y in (("b", "a"), ("c", "a"), ("c", "b")):
        for col, fmt in (("R_1x", num), ("net_1x", pct)):
            diff = a_trades[x][col].mean() - a_trades[y][col].mean()
            lo, hi = ci(a_dist[x][col] - a_dist[y][col])
            rows.append([f"{x}−{y}", "R" if col == "R_1x" else "%", fmt(diff), f"[{fmt(lo)}, {fmt(hi)}]",
                         "유의" if lo > 0 or hi < 0 else "유의하지 않음"])
    print(table(["비교", "단위", "차이", "95% CI", "판정"], rows))

    for key, label in (("symbol", "종목별"), ("side", "롱(1)/숏(−1)별"), ("year", "진입 연도별")):
        print(f"\n### {label}\n")
        for m in STOP_ATR:
            print(f"방식 {m}\n")
            print(table(header_a, group_rows_a(a_trades[m], key)))
            print()

    # ---------------- 질문 B ----------------
    print("\n## 질문 B — sweep 후 반전 진입\n")
    both = {s: int(sweep_flags(data[s][0]).all(axis=1).sum()) for s in SYMBOLS}
    print("양쪽 동시 sweep(제외) 봉 수: " + ", ".join(f"{s} {v}" for s, v in both.items()) + "\n")
    b_trades, b_random, daily1, daily2, bars_b = {}, {}, {}, {}, {}
    for si, s in enumerate(SYMBOLS):
        df, funding = data[s]
        for h in HORIZONS:
            ev = add_returns(sweep_trades(df, h), df, funding).assign(symbol=s, h=h)
            n_long, n_short = int((ev["side"] > 0).sum()), int((ev["side"] < 0).sum())
            rnd = random_trades(df, h, n_long, n_short, np.random.default_rng([SEED, si, h]))
            b_trades[(s, h)] = ev
            b_random[(s, h)] = add_returns(rnd, df, funding).assign(symbol=s, h=h)
            b1 = bar_returns(ev, df, fbar[s], COST_1X)
            bars_b[(s, h)] = (b1, bar_returns(ev, df, fbar[s], 2 * COST_1X))
            daily1[(s, h)] = daily_returns(b1)
            daily2[(s, h)] = daily_returns(bars_b[(s, h)][1])
    sr_obs = np.array([per_obs_sharpe(daily1[k]) for k in daily1])
    sr_var = float(np.var(sr_obs, ddof=1))
    dsr = cell_dsr(daily1, sr_var)
    print(f"DSR: n_trials = {N_TRIALS}, 12셀 비용 1배 일간 관측당 Sharpe 표본분산 = {sr_var:.6g}\n")

    def b_row(name, ev, rnd):
        d1, d2 = boot.means(ev["entry_time"], ev["net_1x"]), boot.means(ev["entry_time"], ev["net_2x"])
        dr = boot.means(rnd["entry_time"], rnd["net_1x"])
        diff_lo, diff_hi = ci(d1 - dr)
        return [name, len(ev), f"{int((ev['side'] > 0).sum())}/{int((ev['side'] < 0).sum())}",
                pct(ev["net_1x"].mean()), f"[{pct(ci(d1)[0])}, {pct(ci(d1)[1])}]",
                pct(ev["net_2x"].mean()), f"[{pct(ci(d2)[0])}, {pct(ci(d2)[1])}]",
                pct((ev["net_1x"] > 0).mean(), 1), pct(rnd["net_1x"].mean()),
                pct(ev["net_1x"].mean() - rnd["net_1x"].mean()), f"[{pct(diff_lo)}, {pct(diff_hi)}]"]

    header_b = ["그룹", "거래 수", "롱/숏", "평균 순수익 1배", "95% CI", "평균 순수익 2배", "95% CI", "승률",
                "무작위 평균 1배", "sweep−무작위", "차이 95% CI"]
    print("### 셀별 판정 (criteria.yaml v1: 비용 2배 Sharpe > 0.5 그리고 DSR > 0.95)\n")
    rows, passed = [], []
    for s in SYMBOLS:
        for h in HORIZONS:
            m1 = compute_metrics(daily1[(s, h)], PPY)
            m2 = compute_metrics(daily2[(s, h)], PPY)
            ok = cell_passes(m2["sharpe"], dsr[(s, h)])
            if ok:
                passed.append(f"{s} h={h}")
            rows.append([s, h, len(b_trades[(s, h)]), num(m1["sharpe"], 2), num(m2["sharpe"], 2),
                         num(dsr[(s, h)], 4), pct(max_drawdown(bars_b[(s, h)][0]), 1),
                         "통과" if ok else "미통과"])
    print(table(["종목", "h", "거래 수", "Sharpe 1배", "Sharpe 2배", "DSR", "MDD 1배(참고)", "판정"], rows))
    print(f"\n**질문 B 판정: {'통과' if passed else '미통과'}** (통과 셀 {len(passed)}/12"
          + (f": {', '.join(passed)}" if passed else "") + ")\n")

    print("### 셀별 이벤트 스터디 (sweep vs 무작위, 순수익률)\n")
    print(table(header_b, [b_row(f"{s} h={h}", b_trades[(s, h)], b_random[(s, h)])
                           for s in SYMBOLS for h in HORIZONS]))

    print("\n### h별 3종목 합산 (참고)\n")
    rows, ref = [], []
    for h in HORIZONS:
        ev = pd.concat([b_trades[(s, h)] for s in SYMBOLS], ignore_index=True)
        rnd = pd.concat([b_random[(s, h)] for s in SYMBOLS], ignore_index=True)
        rows.append(b_row(f"h={h}", ev, rnd))
        p1 = daily_returns(pooled_bars([bars_b[(s, h)][0] for s in SYMBOLS]))
        p2 = daily_returns(pooled_bars([bars_b[(s, h)][1] for s in SYMBOLS]))
        ref.append([h, num(compute_metrics(p1, PPY)["sharpe"], 2), num(compute_metrics(p2, PPY)["sharpe"], 2),
                    pct(compute_metrics(p1, PPY)["max_drawdown"], 1)])
    print(table(header_b, rows))
    print("\n동일가중 3종목 포트폴리오 일 수익률 (참고, 판정 미사용)\n")
    print(table(["h", "Sharpe 1배", "Sharpe 2배", "MDD 1배"], ref))

    for key, label in (("symbol", "종목별"), ("side", "롱(1)/숏(−1)별"), ("year", "진입 연도별")):
        print(f"\n### {label} (h별 3종목 합산)\n")
        for h in HORIZONS:
            ev = pd.concat([b_trades[(s, h)] for s in SYMBOLS], ignore_index=True)
            rnd = pd.concat([b_random[(s, h)] for s in SYMBOLS], ignore_index=True)
            rows = []
            for name, g in ev.groupby(key):
                r = rnd[rnd[key] == name]
                rows.append([name, len(g), pct(g["net_1x"].mean()), pct(g["net_2x"].mean()),
                             pct((g["net_1x"] > 0).mean(), 1), len(r), pct(r["net_1x"].mean()),
                             pct(g["net_1x"].mean() - r["net_1x"].mean())])
            print(f"h={h}\n")
            print(table(["그룹", "거래 수", "평균 순수익 1배", "평균 순수익 2배", "승률", "무작위 수",
                         "무작위 평균 1배", "sweep−무작위"], rows))
            print()


if __name__ == "__main__":
    main()
