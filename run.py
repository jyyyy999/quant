"""quant-lab CLI: backtesting, strategy research, and Alpaca paper trading.

예)
  python run.py backtest --source binance --symbol BTCUSDT --interval 4h --strategy sma_cross
      --param fast=20 --param slow=100 --fee-bps 4
  python run.py backtest --source binance --symbol BTCUSDT --interval 4h --strategy sma_cross --funding auto
  python run.py optimize --source yfinance --symbol SPY --strategy donchian --grid entry=20,55,100 --grid exit=10,20
  python run.py walkforward --source binance --symbol SOLUSDT --strategy ts_momentum --train 730 --test 180
  python run.py portfolio --source yfinance --symbols SPY,QQQ,GLD --strategies sma_cross,ts_momentum
      --allocation risk_parity --rebalance monthly
  python run.py ml --source binance --symbol BTCUSDT --strategy ml_lgbm --param label=triple_barrier
  python run.py research --config research/configs/example.yaml --jobs 4
  python run.py portfolio --source yfinance --portfolio research/hypotheses/h1_etf_trend.yaml
  python run.py live --portfolio research/hypotheses/h1_etf_trend.yaml --dry-run --as-of 2026-11-27
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from quant import data as qd
from quant.engine import EXECUTIONS, BacktestConfig, buy_and_hold, infer_periods_per_year
from quant.metrics import compare_table, format_table, result_metrics
from quant.portfolio import (
    ALLOCATIONS,
    REBALANCES,
    CloseOnlyWarning,
    portfolio_fee_sensitivity,
    run_portfolio,
)
from quant.portfolio_config import PortfolioSpec, load_portfolio_spec, run_spec
from quant.report import REPORT_DIR, build_report
from quant.research import (
    best_params,
    fee_sensitivity,
    grid_search,
    oos_fee_sensitivity,
    prices_of,
    run_strategy,
    walk_forward,
)
from quant.strategies import REGISTRY, get_strategy, list_strategies
from quant.tracking import DEFAULT_HISTORY_COMMANDS, SORT_KEYS, RunRecord, history, record_run

DEFAULT_XSEC_UNIVERSE = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
DEFAULT_CRYPTO_UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]

# 시장별 기본 비용 가정 (CLI 인자로 덮어쓰기 가능)
#   fee/slippage: 편도 bps, holding: 연율, side: 보유비용 부과 방향
COST_DEFAULTS = {
    "binance-futures": dict(fee_bps=4.0, slippage_bps=1.0, holding_cost_annual=0.10, holding_cost_side="both"),
    "binance-spot": dict(fee_bps=10.0, slippage_bps=1.0, holding_cost_annual=0.0, holding_cost_side="both"),
    "stock": dict(fee_bps=1.0, slippage_bps=1.0, holding_cost_annual=0.01, holding_cost_side="short"),
}


# ---------------------------------------------------------------------------
# 인자 파싱 유틸
# ---------------------------------------------------------------------------
def parse_value(s: str) -> Any:
    low = s.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def coerce(value: Any, default: Any) -> Any:
    """전략 기본값 타입에 맞춘다 (int 파라미터에 20.0이 들어오는 것 방지)."""
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int) and isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def parse_params(items: list[str] | None, strategy: str) -> dict[str, Any]:
    defaults = REGISTRY[strategy].default_params
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param 형식 오류: {it} (예: fast=20)")
        k, v = it.split("=", 1)
        out[k.strip()] = coerce(parse_value(v), defaults.get(k.strip()))
    return out


def parse_grid(items: list[str] | None, strategy: str) -> dict[str, list]:
    defaults = REGISTRY[strategy].default_params
    out: dict[str, list] = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--grid 형식 오류: {it} (예: entry=20,55,100)")
        k, v = it.split("=", 1)
        out[k.strip()] = [coerce(parse_value(x), defaults.get(k.strip())) for x in v.split(",") if x.strip()]
    return out


# ---------------------------------------------------------------------------
# 데이터 & 설정
# ---------------------------------------------------------------------------
def market_of(args: argparse.Namespace) -> str:
    if args.source == "binance":
        return "crypto"
    if args.source == "yfinance":
        return "stock"
    return args.asset_class


def load_data(args: argparse.Namespace, multi: bool) -> tuple[pd.DataFrame, str]:
    """(데이터, 라벨) 반환. multi=True면 종가 패널."""
    market = market_of(args)
    use_cache = not args.no_cache
    if multi:
        if market != "stock":
            raise SystemExit("크로스섹션 모멘텀은 주식 전용입니다 (--source yfinance 또는 --asset-class stock)")
        symbols = [s.strip().upper() for s in (args.symbols or ",".join(DEFAULT_XSEC_UNIVERSE)).split(",")]
        if args.source == "yfinance":
            frames = {s: qd.load_yfinance(s, args.interval, args.start, args.end, use_cache, args.refresh)
                      for s in symbols}
        elif args.source == "synthetic":
            frames = qd.generate_synthetic_universe(symbols, n_bars=args.bars, seed=args.seed, market="stock")
        else:
            raise SystemExit("다종목 전략은 yfinance 또는 synthetic 소스만 지원")
        data = qd.closes_panel(frames)
        label = f"{len(symbols)} tickers"
    else:
        if args.source == "binance":
            data = qd.load_binance(args.symbol, args.interval, args.binance_market, args.start, args.end,
                                   use_cache, args.refresh)
        elif args.source == "yfinance":
            data = qd.load_yfinance(args.symbol, args.interval, args.start, args.end, use_cache, args.refresh)
        elif args.source == "csv":
            if not args.csv_path:
                raise SystemExit("--source csv에는 --csv-path가 필요합니다")
            data = qd.load_csv(args.csv_path, market, args.start, args.end)
        else:
            data = qd.generate_synthetic(n_bars=args.bars, interval=args.interval, market=market, seed=args.seed)
        label = args.symbol if args.source != "synthetic" else f"SYNTH(seed={args.seed})"
    interval = args.interval if args.source in ("binance", "yfinance", "synthetic") else None
    data.attrs["market"] = market
    data.attrs["periods_per_year"] = infer_periods_per_year(data.index, market, interval)
    if len(data) < 50:
        raise SystemExit(f"데이터가 너무 적습니다 ({len(data)} bars)")
    return data, label


def load_funding(args: argparse.Namespace, data: pd.DataFrame) -> pd.Series | None:
    """--funding auto: Binance 선물이면 데이터 구간의 실제 펀딩비(정산 시각 시계열)를 로드한다.

    선물이 아니면(현물/주식/csv/synthetic) 펀딩비가 없으므로 경고 후 None (기존 동작).
    """
    if getattr(args, "funding", "off") != "auto":
        return None
    if args.source != "binance" or args.binance_market != "futures":
        print("[경고] --funding auto는 Binance 선물(--source binance --binance-market futures)에서만 동작합니다. "
              "펀딩비 없이 실행합니다.")
        return None
    step = qd.interval_to_timedelta(args.interval)
    # 마지막 바 종가 시각의 정산까지 포함하도록 end를 1ms 늘린다 (end는 미포함)
    end = data.index[-1] + step + pd.Timedelta(milliseconds=1)
    try:
        df = qd.load_binance_funding(args.symbol, data.index[0], end, not args.no_cache, args.refresh)
    except RuntimeError as e:
        raise SystemExit(f"펀딩비 로드 실패: {e}") from e
    if df.empty:
        raise SystemExit("데이터 구간에 해당하는 펀딩비가 없습니다")
    print(f"[funding] {args.symbol} 펀딩비 {len(df)}건 로드 ({df.index[0]:%Y-%m-%d %H:%M} ~ "
          f"{df.index[-1]:%Y-%m-%d %H:%M} UTC)")
    return df["funding_rate"]


def make_config(args: argparse.Namespace, data: pd.DataFrame,
                funding: pd.Series | None = None) -> BacktestConfig:
    market = data.attrs["market"]
    key = "stock" if market == "stock" else f"binance-{args.binance_market}"
    d = dict(COST_DEFAULTS[key])
    if funding is not None and args.holding_cost is None:
        # 실제 펀딩비를 쓰므로 '평균 펀딩 근사' 고정 연율 보유비용 기본값은 이중 계상을 막기 위해 끈다
        d["holding_cost_annual"] = 0.0
        print("[funding] 실제 펀딩비를 반영하므로 고정 연율 보유비용 기본값은 0으로 둡니다 "
              "(--holding-cost로 명시하면 추가 부과).")
    for arg, field in (("fee_bps", "fee_bps"), ("slippage_bps", "slippage_bps"),
                       ("holding_cost", "holding_cost_annual"), ("holding_side", "holding_cost_side")):
        if getattr(args, arg) is not None:
            d[field] = getattr(args, arg)
    execution = getattr(args, "execution", None) or "close"
    if execution == "next_open" and args.command != "portfolio" and "open" not in data.columns:
        raise SystemExit("--execution next_open은 시가가 있는 단일 종목 OHLCV 데이터에서만 지원합니다 "
                         "(다종목 종가 패널 전략은 portfolio 명령을 쓰세요)")
    return BacktestConfig(**d, max_leverage=args.leverage, market=market,
                          periods_per_year=data.attrs["periods_per_year"], execution=execution)


def execution_rule(cfg: BacktestConfig) -> str:
    """리포트 설정 표의 '체결 규칙' 문구."""
    if cfg.execution == "next_open":
        return ("바 t 종가 신호 → 바 t+1 시가 체결 (밤사이 갭은 직전 포지션, 장중 수익은 새 포지션, "
                "거래비용은 시가 체결 시점에 부과)")
    return "바 t 종가 신호 → 바 t 종가 체결, 바 t+1 수익부터 반영 (shift 1)"


def settings_dict(args: argparse.Namespace, cfg: BacktestConfig, label: str, extra: dict | None = None,
                  funding: pd.Series | None = None) -> dict:
    src = args.source + (f" ({args.binance_market})" if args.source == "binance" else "")
    out = {
        "데이터": f"{src} · {label} · {args.interval}",
        "전략": args.strategy,
        "수수료/슬리피지 (편도)": f"{cfg.fee_bps:g} bps / {cfg.slippage_bps:g} bps",
        "보유비용": f"연 {cfg.holding_cost_annual * 100:g}% ({cfg.holding_cost_side})",
    }
    if funding is not None:
        out["펀딩비"] = (f"Binance 실제 펀딩비 {len(funding)}건 (롱 지불 / 숏 수취, 정산 시각 포지션 기준, "
                      "바 안의 정산 합산)")
    out["체결 규칙"] = execution_rule(cfg)
    out.update(extra or {})
    return out


def default_out(args: argparse.Namespace, label: str) -> Path:
    sym = label.replace(" ", "").replace("(", "_").replace(")", "").replace("=", "")
    return REPORT_DIR / f"{args.command}_{args.source}_{sym}_{args.interval}_{args.strategy}.html"


def print_metrics(strat, bench, label: str) -> None:
    print(format_table(compare_table(strat, bench, (label, "Buy & Hold"))).to_string())


def source_label(args: argparse.Namespace, funding: pd.Series | None = None) -> str:
    # 실제 펀딩비를 반영한 실행은 results.db에서 구분되도록 '+funding'을 붙인다 (스키마 변경 없이)
    # 시가 체결(next_open) 실행도 같은 방식으로 '+next_open'을 붙인다
    return (args.source + (f"-{args.binance_market}" if args.source == "binance" else "")
            + ("+funding" if funding is not None else "")
            + ("+next_open" if getattr(args, "execution", None) == "next_open" else ""))


def track_run(args: argparse.Namespace, command: str, data: pd.DataFrame, label: str, cfg: BacktestConfig,
              metrics: dict, report_path: Path, params: dict, grid: dict | None = None,
              period: tuple[pd.Timestamp, pd.Timestamp] | None = None,
              funding: pd.Series | None = None) -> int:
    """실행 이력을 results.db에 저장하고 행 id를 반환한다 (리포트 생성 후 호출).

    period: 지표가 계산된 실제 구간 (생략 시 데이터 전체). walkforward는 OOS 구간을 넘긴다.
    funding: 펀딩비를 반영했다면 그 시계열 (source에 '+funding' 표시).
    """
    start, end = period if period is not None else (data.index[0], data.index[-1])
    run_id = record_run(RunRecord(
        command=command,
        strategy=args.strategy,
        params=params,
        grid=grid,
        source=source_label(args, funding),
        symbol=label,
        metrics=metrics,
        interval=args.interval if args.source in ("binance", "yfinance", "synthetic") else None,
        start_date=pd.Timestamp(start).strftime("%Y-%m-%d"),
        end_date=pd.Timestamp(end).strftime("%Y-%m-%d"),
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
        holding_cost_annual=cfg.holding_cost_annual,
        holding_cost_side=cfg.holding_cost_side,
        report_path=str(report_path),
    ))
    print(f"실행 이력 저장: results.db (id={run_id})")
    return run_id


# ---------------------------------------------------------------------------
# 서브커맨드
# ---------------------------------------------------------------------------
def cmd_backtest(args: argparse.Namespace) -> Path:
    strat_cls = REGISTRY[args.strategy]
    data, label = load_data(args, strat_cls.multi_asset)
    funding = load_funding(args, data)
    cfg = make_config(args, data, funding)
    params = parse_params(args.param, args.strategy)
    strategy = get_strategy(args.strategy, **params)
    res = run_strategy(data, strategy, cfg, funding=funding)
    bench = buy_and_hold(prices_of(data), cfg)
    fee_df = fee_sensitivity(data, strategy, cfg, funding=funding)
    print(f"\n[{label}] {strategy}")
    print_metrics(res, bench, args.strategy)
    path = build_report(f"Backtest · {label} · {strategy}", res, bench,
                        settings_dict(args, cfg, label, {"파라미터": strategy.params}, funding),
                        args.out or default_out(args, label), args.strategy, fee_df=fee_df)
    track_run(args, "backtest", data, label, cfg, result_metrics(res), path, strategy.params, funding=funding)
    print(f"\n리포트: {path}")
    return path


def cmd_optimize(args: argparse.Namespace) -> Path:
    strat_cls = REGISTRY[args.strategy]
    data, label = load_data(args, strat_cls.multi_asset)
    funding = load_funding(args, data)
    cfg = make_config(args, data, funding)
    grid = parse_grid(args.grid, args.strategy) or dict(strat_cls.param_grid)
    base = parse_params(args.param, args.strategy)
    constraint = args.constraint if args.constraint is not None else strat_cls.param_constraint
    gs = grid_search(data, args.strategy, grid, cfg, constraint, base, sort_by=args.metric, funding=funding)
    chosen = best_params(gs, list(grid), args.metric)
    strategy = get_strategy(args.strategy, **{**base, **chosen})
    res = run_strategy(data, strategy, cfg, funding=funding)
    bench = buy_and_hold(prices_of(data), cfg)
    fee_df = fee_sensitivity(data, strategy, cfg, funding=funding)
    cols = list(grid) + ["total_return", "cagr", "sharpe", "max_drawdown", "n_trades"]
    print(f"\n[{label}] 그리드 {len(gs)}개 조합 (제약: {constraint or '없음'}), 상위 {args.top}:")
    print(gs[cols].head(args.top).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n최적(인샘플 {args.metric}): {chosen}")
    print_metrics(res, bench, args.strategy)
    note = ("주의: 전체 표본에서 고른 '최적' 파라미터의 인샘플 결과입니다. 선택 편향 때문에 실제 기대 성과보다 "
            "낙관적입니다. 워크포워드(walkforward)로 검증하세요.")
    print("\n" + note)
    path = build_report(f"Optimize · {label} · {args.strategy}", res, bench,
                        settings_dict(args, cfg, label, {"그리드": grid, "제약": constraint or "없음",
                                                         "선택 기준": args.metric, "선택 파라미터": strategy.params},
                                      funding),
                        args.out or default_out(args, label), args.strategy,
                        grid_df=gs, grid_keys=list(grid), grid_metric=args.metric, fee_df=fee_df, notes=[note])
    track_run(args, "optimize", data, label, cfg, result_metrics(res), path, strategy.params, grid=grid,
              funding=funding)
    print(f"리포트: {path}")
    return path


def cmd_walkforward(args: argparse.Namespace) -> Path:
    strat_cls = REGISTRY[args.strategy]
    data, label = load_data(args, strat_cls.multi_asset)
    funding = load_funding(args, data)
    cfg = make_config(args, data, funding)
    grid = parse_grid(args.grid, args.strategy) or dict(strat_cls.param_grid)
    base = parse_params(args.param, args.strategy)
    constraint = args.constraint if args.constraint is not None else strat_cls.param_constraint
    wf = walk_forward(data, args.strategy, grid, cfg, args.train, args.test, constraint, base, args.metric,
                      funding=funding)
    fee_df = oos_fee_sensitivity(wf, cfg)
    w = wf.windows
    print(f"\n[{label}] 워크포워드 {len(w)}개 창 (train {args.train}일 / test {args.test}일)")
    show = w.copy()
    for c in ("train_start", "train_end", "test_end"):
        show[c] = pd.to_datetime(show[c]).dt.strftime("%Y-%m-%d")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n이어붙인 OOS 결과 ({wf.oos.returns.index[0]:%Y-%m-%d} ~ {wf.oos.returns.index[-1]:%Y-%m-%d}):")
    print_metrics(wf.oos, wf.benchmark, f"{args.strategy} (OOS)")
    note = ("OOS 구간 성과만 표시합니다. 각 창의 파라미터는 직전 학습 구간에서만 선택되었습니다. "
            "그래도 전략/그리드 자체를 이 데이터를 보고 골랐다면 여전히 선택 편향이 남습니다.")
    path = build_report(f"Walk-forward · {label} · {args.strategy}", wf.oos, wf.benchmark,
                        settings_dict(args, cfg, label, {"그리드": grid, "제약": constraint or "없음",
                                                         "학습/검증 창": f"{args.train}일 / {args.test}일 (롤링)",
                                                         "선택 기준": args.metric}, funding),
                        args.out or default_out(args, label), f"{args.strategy} (OOS)",
                        fee_df=fee_df, wf_windows=w, wf_metric=args.metric, notes=[note])
    # 워크포워드 지표는 OOS 기준. 창별 선택 파라미터를 함께 남긴다.
    selected = [{k: row[f"param_{k}"] for k in grid} for row in w.to_dict("records")]
    oos_period = (wf.oos.returns.index[0], wf.oos.returns.index[-1])  # 지표가 계산된 실제 OOS 구간
    track_run(args, "walkforward", data, label, cfg, result_metrics(wf.oos), path,
              {"base": base, "windows": len(w), "selected_per_window": selected}, grid=grid, period=oos_period,
              funding=funding)
    print(f"\n리포트: {path}")
    return path


def load_panel(args: argparse.Namespace) -> tuple[pd.DataFrame, str, pd.DataFrame | None]:
    """포트폴리오용 종가 패널 (주식/크립토 모두). (데이터, 라벨, 시가 패널 | None) 반환.

    시가 패널은 --execution next_open일 때만 만든다 (종가 패널과 같은 인덱스/컬럼).
    """
    market = market_of(args)
    use_cache = not args.no_cache
    default = DEFAULT_XSEC_UNIVERSE if market == "stock" else DEFAULT_CRYPTO_UNIVERSE
    symbols = [s.strip().upper() for s in (args.symbols or ",".join(default)).split(",") if s.strip()]
    if not symbols:
        raise SystemExit("--symbols에 종목이 하나 이상 필요합니다")
    if args.source == "yfinance":
        frames = {s: qd.load_yfinance(s, args.interval, args.start, args.end, use_cache, args.refresh)
                  for s in symbols}
    elif args.source == "binance":
        frames = {s: qd.load_binance(s, args.interval, args.binance_market, args.start, args.end,
                                     use_cache, args.refresh) for s in symbols}
    elif args.source == "synthetic":
        frames = qd.generate_synthetic_universe(symbols, n_bars=args.bars, seed=args.seed, market=market)
    else:
        raise SystemExit("portfolio는 yfinance, binance, synthetic 소스만 지원합니다")
    data = qd.closes_panel(frames)
    data.attrs["market"] = market
    data.attrs["periods_per_year"] = infer_periods_per_year(data.index, market, args.interval)
    if len(data) < 50:
        raise SystemExit(f"데이터가 너무 적습니다 ({len(data)} bars)")
    opens = None
    if getattr(args, "execution", None) == "next_open":
        opens = pd.DataFrame({s: f["open"] for s, f in frames.items()}).reindex(index=data.index,
                                                                                 columns=data.columns)
    return data, f"{len(symbols)} symbols", opens


def parse_strategy_params(items: list[str] | None, names: list[str]) -> dict[str, dict[str, Any]]:
    """--param '전략.키=값' → {전략: {키: 값}}."""
    out: dict[str, dict[str, Any]] = {n: {} for n in names}
    for it in items or []:
        if "=" not in it or "." not in it.split("=", 1)[0]:
            raise SystemExit(f"--param 형식 오류: {it} (portfolio에서는 전략.키=값, 예: sma_cross.fast=20)")
        left, v = it.split("=", 1)
        name, key = (x.strip() for x in left.split(".", 1))
        if name not in out:
            raise SystemExit(f"--param이 --strategies에 없는 전략을 가리킵니다: {name}")
        out[name][key] = coerce(parse_value(v), REGISTRY[name].default_params.get(key))
    return out


# --portfolio YAML이 정하는 portfolio 인자: (인자 이름, CLI 기본값, 설정 값을 꺼내는 함수).
# 기본값이 None인 인자는 명시 여부를 정확히 안다. --leverage/--interval은 다른 명령과 공유하는 기본값이라
# 기본값과 다른 값만 충돌로 본다.
_SPEC_ARGS = (
    ("allocation", None, lambda spec: spec.allocation),
    ("rebalance", None, lambda spec: spec.rebalance),
    ("vol_window", None, lambda spec: spec.vol_window),
    ("execution", None, lambda spec: spec.execution),
    ("leverage", 1.0, lambda spec: spec.max_leverage),
    ("interval", "1d", lambda spec: spec.interval),
)
_PORTFOLIO_DEFAULTS = {"allocation": "equal", "rebalance": "monthly", "vol_window": 60}
_SPEC_ONLY_ARGS = ("strategies", "param", "symbols", "fee_bps", "slippage_bps", "holding_cost", "holding_side")


def apply_portfolio_spec(args: argparse.Namespace) -> PortfolioSpec:
    """--portfolio YAML을 읽어 args를 그 설정으로 채운다 (라이브와 같은 설정 파일).

    YAML이 정하는 값을 CLI로 다르게 주면 두 설정이 어긋나므로 SystemExit.
    기간(--start/--end)과 데이터 소스만 CLI로 정한다.
    """
    try:
        spec = load_portfolio_spec(args.portfolio)
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"--portfolio: {e}") from e
    given = [f"--{name.replace('_', '-')}" for name in _SPEC_ONLY_ARGS if getattr(args, name) is not None]
    for name, default, value in _SPEC_ARGS:
        current = getattr(args, name)
        if current != default and current != value(spec):
            given.append(f"--{name.replace('_', '-')}")
        setattr(args, name, value(spec))
    if given:
        raise SystemExit(f"--portfolio는 {', '.join(given)}와 함께 쓸 수 없습니다 (설정 파일 값을 사용)")
    args.symbols = ",".join(spec.symbols)
    args.strategies = ",".join(name for name, _ in spec.strategies)
    args.asset_class = spec.market
    if market_of(args) != spec.market:
        raise SystemExit(f"--portfolio 설정은 {spec.market} 시장입니다 (--source {args.source} 불가)")
    return spec


def cmd_portfolio(args: argparse.Namespace) -> Path:
    spec = apply_portfolio_spec(args) if args.portfolio else None
    for name, default in _PORTFOLIO_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if not args.strategies:
        raise SystemExit("--strategies 또는 --portfolio가 필요합니다")
    names = [n.strip() for n in args.strategies.split(",") if n.strip()]
    unknown = [n for n in names if n not in REGISTRY]
    if unknown or not names:
        raise SystemExit(f"알 수 없는 전략 {unknown}. 사용 가능: {', '.join(list_strategies())}")
    data, label, opens = load_panel(args)
    try:
        with warnings.catch_warnings():  # 같은 내용을 아래에서 [경고]로 직접 출력한다
            warnings.simplefilter("ignore", CloseOnlyWarning)
            if spec is not None:  # 라이브(run.py live --portfolio)와 같은 계산 경로
                cfg = spec.backtest_config(data.index)
                strategies = spec.build_strategies()
                pr = run_spec(spec, {}, closes=data, opens=opens)
            else:
                cfg = make_config(args, data)
                params = parse_strategy_params(args.param, names)
                strategies = [get_strategy(n, **params[n]) for n in names]
                pr = run_portfolio(data, strategies, cfg, args.allocation, args.rebalance, args.vol_window,
                                   opens=opens)
    except (ValueError, KeyError) as e:
        raise SystemExit(str(e)) from e
    bench = buy_and_hold(data, cfg)
    fee_df = portfolio_fee_sensitivity(data, pr, cfg, opens=opens)
    pname = f"portfolio[{args.allocation}/{args.rebalance}]"
    notes = [("포트폴리오 성과는 수수료·슬리피지·보유비용을 모두 반영한 값입니다. "
              "Buy & Hold는 비용 없는 종목 동일비중(매 바 리밸런싱) 기준입니다.")]
    variant = ""
    if pr.close_only_strategies:
        names_ = ", ".join(pr.close_only_strategies)
        variant = f"{names_}: 종가 채널 변형 (high/low 대신 종가 사용)"
        warn = (f"{names_}은(는) high/low가 필요한 전략이지만 종가 패널로 실행되어 '종가 채널 변형'으로 동작합니다. "
                "실제 고가/저가 기준 결과와 다릅니다.")
        print(f"[경고] {warn}")
        notes.append(warn)
    print(f"\n[{label}] {pname}: {', '.join(str(s) for s in strategies)}")
    print(f"sleeve {pr.shares.shape[1]}개, 배분 갱신 {len(pr.rebalance_dates)}회")
    print_metrics(pr.result, bench, pname)
    print("\n평균 sleeve 자본 비중 (상위 15):")
    print(pr.shares.mean().sort_values(ascending=False).head(15).map("{:.1%}".format).to_string())
    default_name = (f"portfolio_{args.source}_{len(data.columns)}sym_{args.interval}_"
                    f"{args.allocation}_{args.rebalance}.html")
    path = build_report(f"Portfolio · {label} · {args.allocation}/{args.rebalance}", pr.result, bench,
                        {"데이터": f"{args.source} · {', '.join(data.columns)} · {args.interval}",
                         "전략(sleeve)": ", ".join(str(s) for s in strategies),
                         **({"입력 변형": variant} if variant else {}),
                         "배분 / 리밸런싱": f"{args.allocation} / {args.rebalance} (변동성 창 {args.vol_window}바)",
                         "수수료/슬리피지 (편도)": f"{cfg.fee_bps:g} bps / {cfg.slippage_bps:g} bps",
                         "보유비용": f"연 {cfg.holding_cost_annual * 100:g}% ({cfg.holding_cost_side})",
                         "체결 규칙": execution_rule(cfg) + " (엔진)"},
                        args.out or REPORT_DIR / default_name, pname, fee_df=fee_df, notes=notes)
    print(f"\n리포트: {path}")
    return path


def cmd_history(args: argparse.Namespace) -> None:
    commands = tuple(c.strip() for c in args.run_commands.split(",") if c.strip())
    try:
        df = history(top=args.top, sort=args.sort, commands=commands)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if df.empty:
        print("조건에 맞는 실행 이력이 없습니다 (results.db).")
        return
    cols = ["id", "created_at", "command", "basis", "strategy", "symbol", "interval", "start_date", "end_date",
            "params_json", "fee_bps", "slippage_bps", "total_return", "cagr", "sharpe", "max_drawdown",
            "n_trades", "report_path"]
    print(f"\n실행 이력 상위 {len(df)}건 (정렬: {args.sort} 내림차순, command: {','.join(commands)})")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if "optimize" in commands:
        print("\n[주의] optimize 행은 그리드에서 고른 인샘플 최고 결과입니다 (선택 편향으로 과대평가됨). "
              "기대 성과로 보고하지 말고 walkforward(OOS) 결과와 함께 보세요.")


def cmd_ml(args: argparse.Namespace) -> Path:
    from quant.ml.evaluate import evaluate_ml_strategy
    from quant.strategies.ml_lgbm import MLStrategy

    strategy = get_strategy(args.strategy, **parse_params(args.param, args.strategy))
    if not isinstance(strategy, MLStrategy):
        raise SystemExit(f"ml 커맨드는 ML 전략 전용입니다 (예: --strategy ml_lgbm), 받은 값: {args.strategy}")
    data, label = load_data(args, False)
    cfg = make_config(args, data)
    ev = evaluate_ml_strategy(data, strategy, cfg)
    wf = ev.wf
    print(f"\n[{label}] {strategy}")
    print(f"워크포워드 재학습 {len(ev.windows)}회 (학습 {strategy.p('train_bars')}바 / 재학습 주기 "
          f"{strategy.p('retrain_every')}바 / embargo {strategy.p('embargo')}바)")
    cols = ["train_end", "n_train", "is_auc", "oos_auc", "is_sharpe", "oos_sharpe"]
    show = ev.windows[cols].copy()
    show["train_end"] = pd.to_datetime(show["train_end"]).dt.strftime("%Y-%m-%d")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n피처 중요도 (gain 비중 상위 10):")
    print(ev.importance.head(10).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n이어붙인 OOS 결과 ({wf.oos.returns.index[0]:%Y-%m-%d} ~ {wf.oos.returns.index[-1]:%Y-%m-%d}):")
    print_metrics(wf.oos, wf.benchmark, f"{args.strategy} (OOS)")
    note = ("OOS 구간 성과만 표시합니다. 각 구간의 모델은 그 시점 이전 데이터로만 재학습되었습니다 (purge + embargo). "
            "그래도 피처/모델 설계 자체를 이 데이터를 보고 골랐다면 선택 편향이 남습니다.")
    path = build_report(f"ML walk-forward · {label} · {args.strategy}", wf.oos, wf.benchmark,
                        settings_dict(args, cfg, label, {"파라미터": strategy.params}),
                        args.out or default_out(args, label), f"{args.strategy} (OOS)", fee_df=ev.fee_df,
                        notes=[note], feature_importance=ev.importance, ml_windows=ev.windows)
    # ML 지표는 이어붙인 OOS 기준 (각 구간 모델은 그 시점 이전 데이터로만 재학습). 파라미터 선택이 없으므로 고정값 저장.
    oos_period = (wf.oos.returns.index[0], wf.oos.returns.index[-1])
    track_run(args, "ml", data, label, cfg, result_metrics(wf.oos), path,
              strategy.params, period=oos_period)
    print(f"\n리포트: {path}")
    return path


# ---------------------------------------------------------------------------
def cmd_research(args: argparse.Namespace) -> Path:
    """전략 × 종목 × 봉간격 매트릭스 워크포워드 (설정: YAML)."""
    from quant.research.matrix import load_config, resume_mode, run_matrix

    try:
        cfg = load_config(args.config)
        run = run_matrix(cfg, jobs=args.jobs, resume=resume_mode(args))
    except ValueError as e:
        raise SystemExit(f"설정 오류: {e}") from e
    if not run.matrix.empty:
        show = run.matrix.drop(columns=["run_id", "oos_returns_path"]).sort_values("oos_sharpe", ascending=False)
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nmatrix: {run.matrix_path}")
    return run.matrix_path


def cmd_research_report(args: argparse.Namespace) -> Path:
    """매트릭스 run 결과 → 단일 HTML 리서치 리포트."""
    from quant.research.matrix import DEFAULT_RESULTS_DIR
    from quant.research.report import build_research_report

    try:
        path = build_research_report(args.run_id, args.cost2x_run_id, args.criteria,
                                     results_dir=args.results_dir or DEFAULT_RESULTS_DIR, out_path=args.out)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"리포트 오류: {e}") from e
    print(f"리포트: {path}")
    return path


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("데이터")
    g.add_argument("--source", choices=["binance", "yfinance", "csv", "synthetic"], default="synthetic")
    g.add_argument("--symbol", default="BTCUSDT")
    g.add_argument("--symbols", help="다종목 전략용 콤마 구분 티커 (기본: 미국 섹터 ETF 9종)")
    g.add_argument("--interval", default="1d", help="1h, 4h, 1d, 1w ...")
    g.add_argument("--binance-market", choices=["futures", "spot"], default="futures")
    g.add_argument("--asset-class", choices=["crypto", "stock"], default="crypto",
                   help="csv/synthetic 소스의 시장 구분 (연율화·비용 기본값에 사용)")
    g.add_argument("--csv-path")
    g.add_argument("--start", help="YYYY-MM-DD (UTC)")
    g.add_argument("--end", help="YYYY-MM-DD (UTC, 미포함)")
    g.add_argument("--refresh", action="store_true", help="캐시 무시하고 다시 다운로드")
    g.add_argument("--no-cache", action="store_true")
    g.add_argument("--bars", type=int, default=2500, help="synthetic 바 개수")
    g.add_argument("--seed", type=int, default=42, help="synthetic 시드")
    s = common.add_argument_group("비용")
    s.add_argument("--fee-bps", type=float)
    s.add_argument("--slippage-bps", type=float)
    s.add_argument("--holding-cost", type=float, help="연율 보유비용 (펀딩/대차), 예: 0.1")
    s.add_argument("--holding-side", choices=["both", "long", "short"])
    s.add_argument("--leverage", type=float, default=1.0,
                   help="|포지션| 상한. max_leverage 파라미터가 있는 전략은 그 값을 우선 사용")
    s.add_argument("--out", help="리포트 경로 (기본: reports/...)")

    # 체결 시점은 엔진을 직접 쓰는 backtest/optimize/walkforward/portfolio 에만 연결한다 (ml은 종가 체결 고정)
    def execution_parent(default: str | None) -> argparse.ArgumentParser:
        parent = argparse.ArgumentParser(add_help=False)
        parent.add_argument_group("체결").add_argument(
            "--execution", choices=list(EXECUTIONS), default=default,
            help="close: 바 t 종가 신호를 바 t 종가에 체결 (기본) / next_open: 바 t+1 시가에 체결 "
                 "(장 마감 후 신호 → 다음 날 시초가 체결하는 라이브 운용과 같은 가정)")
        return parent

    exe = execution_parent("close")
    # portfolio는 None: --portfolio와 충돌하는 명시값을 구분한다 (make_config/load_panel은 None을 close로 해석)
    exe_pf = execution_parent(None)

    single = argparse.ArgumentParser(add_help=False)  # 단일 전략 서브커맨드 전용 인자
    t = single.add_argument_group("전략")
    t.add_argument("--strategy", required=True, choices=list_strategies())
    t.add_argument("--param", action="append", help="전략 파라미터 key=value (반복 가능)")

    # 펀딩비 시계열은 backtest/optimize/walkforward 에만 연결되어 있다 (ml/portfolio는 옵션 없음)
    fund = argparse.ArgumentParser(add_help=False)
    f = fund.add_argument_group("펀딩비")
    f.add_argument("--funding", choices=["off", "auto"], default="off",
                   help="auto: Binance 선물이면 실제 펀딩비(8시간 정산)를 로드해 롱 지불/숏 수취로 반영. "
                        "고정 연율 보유비용 기본값(연 10%%)은 이중 계상 방지를 위해 0이 된다 "
                        "(--holding-cost를 지정하면 추가 부과)")

    p = argparse.ArgumentParser(description="quant-lab 백테스트/리서치 CLI")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("backtest", parents=[common, single, fund, exe], help="단일 파라미터 백테스트")
    opt = sub.add_parser("optimize", parents=[common, single, fund, exe], help="그리드 서치 (인샘플)")
    wfp = sub.add_parser("walkforward", parents=[common, single, fund, exe], help="워크포워드 검증")
    pf = sub.add_parser("portfolio", parents=[common, exe_pf], help="여러 종목 × 여러 전략 포트폴리오 백테스트")
    pg = pf.add_argument_group("포트폴리오")
    pg.add_argument("--strategies",
                    help="콤마 구분 전략 이름 (단일 종목 전략은 종목마다 sleeve 생성). 예: sma_cross,ts_momentum")
    pg.add_argument("--portfolio", help="포트폴리오 설정 YAML (live --portfolio와 같은 파일). 종목·전략·"
                                        "배분·리밸런싱·체결·비용을 이 파일에서 읽는다. "
                                        "예: research/hypotheses/h1_etf_trend.yaml")
    pg.add_argument("--param", action="append",
                    help="전략별 파라미터 '전략.키=값' (반복 가능). 예: sma_cross.fast=20")
    pg.add_argument("--allocation", choices=list(ALLOCATIONS), default=None,
                    help="sleeve 자본 배분: equal(균등, 기본) / inv_vol(역변동성) / risk_parity(위험기여 동일)")
    pg.add_argument("--rebalance", choices=list(REBALANCES), default=None, help="배분 갱신 주기 (기본 monthly)")
    pg.add_argument("--vol-window", type=int, default=None,
                    help="inv_vol/risk_parity 변동성 추정 창 (바, 기본 60)")
    sub.add_parser("ml", parents=[common, single], help="ML 전략 워크포워드 재학습 + 피처 중요도/IS·OOS 리포트")
    live = sub.add_parser("live", help="미국 주식 장 마감 후 Alpaca 페이퍼 트레이딩")
    lg = live.add_argument_group("신호 (--strategy + --symbols 또는 --portfolio 중 하나)")
    lg.add_argument("--strategy", choices=list_strategies())
    lg.add_argument("--param", action="append", help="전략 파라미터 key=value (반복 가능, --strategy 전용)")
    lg.add_argument("--symbols", help="콤마 구분 미국 주식·ETF 티커 (예: SPY,QQQ, --strategy 전용)")
    lg.add_argument("--portfolio", help="포트폴리오 설정 YAML (portfolio --portfolio 백테스트와 같은 파일). "
                                        "목표 비중은 백테스트와 같은 계산의 마지막 바, 다음 세션 시가 체결")
    live.add_argument("--dry-run", action="store_true", help="주문 없이 신호만 기록")
    live.add_argument("--as-of", type=parse_as_of, metavar="YYYY-MM-DD",
                      help="과거 마감 세션 기준으로 신호 계산 (--dry-run 전용)")
    live.add_argument("--fractional", action=argparse.BooleanOptionalAction, default=None,
                      help="목표 비중 → 주식 수 변환에 소수점 주식 사용 (롱만). 생략 시 --portfolio는 YAML의 "
                           "live.fractional, --strategy는 정수 주식")
    for sp in (opt, wfp):
        sp.add_argument("--grid", action="append", help="key=v1,v2,... (반복 가능). 생략 시 전략 기본 그리드")
        sp.add_argument("--constraint", help="파라미터 제약식, 예: 'fast < slow' (생략 시 전략 기본값)")
        sp.add_argument("--metric", default="sharpe", help="선택 기준 지표 (sharpe, cagr, calmar ...)")
    opt.add_argument("--top", type=int, default=10)
    wfp.add_argument("--train", type=float, default=730, help="학습 창 (일)")
    wfp.add_argument("--test", type=float, default=180, help="검증 창 (일)")
    rp = sub.add_parser("research", help="전략 × 종목 × 봉간격 매트릭스 워크포워드 (YAML 설정, 병렬, 이어하기)")
    from quant.research.matrix import add_cli_arguments
    add_cli_arguments(rp)  # --config, --jobs(--workers), --resume, --fresh
    rr = sub.add_parser("research-report", help="매트릭스 run 결과를 HTML 리서치 리포트로 정리")
    rr.add_argument("--run-id", required=True, help="research/results/<run_id>")
    rr.add_argument("--cost2x-run-id", help="같은 설정을 비용 2배로 돌린 run_id (비용 민감도 비교)")
    rr.add_argument("--criteria", help="선정 기준 YAML, 예: research/criteria.yaml (생략 시 판정 생략)")
    rr.add_argument("--results-dir", help="run 디렉터리들의 상위 경로 (기본: 저장소의 research/results)")
    rr.add_argument("--out", help="리포트 경로 (기본: reports/research/<run_id>.html)")
    hp = sub.add_parser("history", help="저장된 실행 이력 조회 (results.db)")
    hp.add_argument("--top", type=int, default=20, help="상위 N건")
    hp.add_argument("--sort", default="sharpe", choices=SORT_KEYS, help="정렬 키 (내림차순)")
    # dest를 따로 둔다: 기본 dest "command"는 서브커맨드 이름(args.command)과 충돌한다
    hp.add_argument("--command", dest="run_commands", default=",".join(DEFAULT_HISTORY_COMMANDS),
                    help="포함할 실행 종류, 콤마 구분 (backtest, optimize, walkforward, ml). "
                         "기본은 인샘플 optimize 제외")
    return p


def parse_as_of(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"YYYY-MM-DD 형식이 아닙니다: {value}") from None


def cmd_live(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from quant.live.broker import AlpacaPaperBroker, BrokerError
    from quant.live.runner import run_portfolio_session, run_session

    if (args.strategy is None) == (args.portfolio is None):
        parser.error("live: --strategy 또는 --portfolio 중 하나만 지정하세요")
    if args.portfolio and (args.symbols or args.param):
        parser.error("live: --portfolio는 --symbols/--param과 함께 쓸 수 없습니다 (설정 파일 값을 사용)")
    if args.strategy and not args.symbols:
        parser.error("live: --strategy에는 --symbols가 필요합니다")
    if args.as_of is not None and not args.dry_run:
        parser.error("live: --as-of는 --dry-run에서만 쓸 수 있습니다")
    extra = {key: value for key, value in (("as_of", args.as_of), ("fractional", args.fractional))
             if value is not None}
    try:
        if args.portfolio:
            spec = load_portfolio_spec(args.portfolio)
            run_portfolio_session(spec, AlpacaPaperBroker(), dry_run=args.dry_run, **extra)
        else:
            strategy = get_strategy(args.strategy, **parse_params(args.param, args.strategy))
            run_session(strategy, args.symbols.split(","), AlpacaPaperBroker(), dry_run=args.dry_run, **extra)
    except (BrokerError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


def main(argv: list[str] | None = None) -> Path | None:
    try:  # Windows 콘솔(cp949)에서 출력 불가 문자로 죽지 않도록
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "live":
        return cmd_live(parser, args)
    if args.command == "history":
        return cmd_history(args)
    if args.command == "research":
        return cmd_research(args)
    if args.command == "research-report":
        return cmd_research_report(args)
    if args.command != "portfolio" and args.source == "binance" and args.binance_market == "spot":
        p = parse_params(args.param, args.strategy)
        if p.get("allow_short"):
            print("[경고] 현물(spot)은 공매도가 불가능합니다. 숏 포지션은 비현실적 가정입니다.")
    handler = {"backtest": cmd_backtest, "optimize": cmd_optimize, "walkforward": cmd_walkforward,
               "portfolio": cmd_portfolio, "ml": cmd_ml}
    return handler[args.command](args)


if __name__ == "__main__":
    main()
