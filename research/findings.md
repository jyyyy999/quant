# 리서치 1단계 결과 — 기준 판정 (us_etf_1d · crypto_1d)

작성 2026-11-29 (Asia/Seoul). 기준: [`research/criteria.yaml`](criteria.yaml) v1 (2026-11-28 사전 고정, **변경·완화 없음**).
새 매트릭스 실행 없이 이미 완료된 4개 run(`research/logs/runs.tsv`)의 저장 결과만 사용했다.

## 결론 요약

**기준을 모두 통과한 조합은 0개다** (us_etf_1d 0/189, crypto_1d 0/90).
따라서 **3단계(페이퍼 트레이딩) 후보도 0개**다.

- 결정적 장벽은 **DSR > 0.95**: 279개 조합 전부 탈락. 최고 DSR은 ETF 0.892(adx_sma·XLC, 단 거래 8회), 크립토 0.759(macd·SOLUSDT).
- ETF에는 DSR 하나만 빼고 나머지 기준(PBO, 비용 2배 Sharpe, 거래 수, breadth, MDD)을 모두 통과한 조합이 8개 있다. 크립토는 DSR에 PBO까지 걸려 **모든 조합이 최소 2개 기준에서 탈락**했다.
- IS 대비 OOS Sharpe는 두 시장 모두 중앙값 기준 약 **63~66% 줄었다**. ETF는 189개 조합 전부, 크립토는 90개 중 88개에서 OOS가 IS보다 낮다.

## 리포트

| run | 비용 (편도) | 리포트 | 비고 |
|---|---|---|---|
| `20261128T152424Z_us_etf_1d` | 3bps (fee 1 + slip 2), 숏 대차 연 1% | [HTML](../reports/research/20261128T152424Z_us_etf_1d.html) | **공식 판정** (2배 run과 짝지음) |
| `20261128T153331Z_us_etf_1d_2x` | 6bps | [HTML](../reports/research/20261128T153331Z_us_etf_1d_2x.html) | 참고용 |
| `20261128T154338Z_crypto_1d` | 8bps (fee 5 + slip 3), 실제 펀딩비 | [HTML](../reports/research/20261128T154338Z_crypto_1d.html) | **공식 판정** (2배 run과 짝지음) |
| `20261128T154458Z_crypto_1d_2x` | 16bps, 실제 펀딩비(1배 그대로) | [HTML](../reports/research/20261128T154458Z_crypto_1d_2x.html) | 참고용 |

생성 명령 (`--results-dir`는 매트릭스를 실행한 작업 디렉터리의 `research/results`):

```
python run.py research-report --run-id 20261128T152424Z_us_etf_1d --cost2x-run-id 20261128T153331Z_us_etf_1d_2x --criteria research/criteria.yaml
python run.py research-report --run-id 20261128T153331Z_us_etf_1d_2x --criteria research/criteria.yaml
python run.py research-report --run-id 20261128T154338Z_crypto_1d --cost2x-run-id 20261128T154458Z_crypto_1d_2x --criteria research/criteria.yaml
python run.py research-report --run-id 20261128T154458Z_crypto_1d_2x --criteria research/criteria.yaml
```

공식 판정은 1배 run 리포트(2배 run과 짝지음)에 있다. 2배 run 단독 리포트는 짝지을 "4배" run이 없어서
`oos_sharpe_cost_2x`를 판정할 수 없고, 그래서 리포트 설계상 전 조합이 탈락으로 표시된다. 리더보드와 PBO 참고용으로만 본다.

모든 수치는 비용 차감 후 워크포워드 OOS다 (train 1095일 / test 182.5일, 학습 창 Sharpe 최고 파라미터 선택).
Sharpe CI는 일 단위 OOS 수익률에 원형 블록 부트스트랩 2000회(seed 0)를 적용해 연율화했다. DSR의 n_trials는
run별 전체 시도 조합 수(ETF 189, 크립토 90, 실패 조합 0)다. OOS 구간은 ETF 1996-01~2026-11(종목별 상장일부터, 중앙값 6220일),
크립토 2022-09~2026-11(중앙값 1404일)이다.

## 1. 통과한 조합

**없음.** 기준별 탈락 조합 수(한 조합이 여러 기준에 걸릴 수 있음):

| 기준 | us_etf_1d (189) | crypto_1d (90) |
|---|---|---|
| DSR > 0.95 | **189** | **90** |
| 전략별 PBO < 0.3 | 105 | 90 |
| 비용 2배 OOS Sharpe > 0.5 | 166 | 60 |
| OOS 거래 수 ≥ 30 | 15 | 64 |
| universe breadth ≥ 30% | 0 | 0 |
| OOS MDD < 40% | 69 | 72 |

DSR 0.95를 넘으려면 필요한 연율 OOS Sharpe(해당 조합의 관측 수·왜도·첨도, run의 n_trials·Sharpe 분산 기준으로 역산):
ETF는 SPY 0.92, GLD 1.01, XLC 1.31(OOS 짧음). 크립토는 SOLUSDT 1.81, BNBUSDT 1.74.
실제 최고치는 ETF 0.70(SPY), 크립토 1.31(SOL)로 이 선에 못 미친다.

## 2. 근소하게 탈락한 조합

### us_etf_1d — DSR 하나만 미달 (나머지 5개 기준 통과)

| 전략 | 종목 | OOS Sharpe [95% CI] | DSR | PBO | 2배 Sharpe | 거래 | MDD | IS Sharpe |
|---|---|---|---|---|---|---|---|---|
| sma_cross | SPY | 0.70 [0.40, 1.00] | 0.666 | 0.225 | 0.69 | 40 | -25.7% | 1.00 |
| adx_sma | GLD | 0.62 [0.22, 1.02] | 0.504 | 0.139 | 0.61 | 54 | -23.8% | 0.99 |
| sma_cross | QQQ | 0.62 [0.26, 0.98] | 0.495 | 0.225 | 0.61 | 35 | -28.6% | 0.87 |
| adx_sma | XLP | 0.59 [0.26, 0.97] | 0.448 | 0.139 | 0.53 | 96 | -26.8% | 1.00 |
| sma_cross | GLD | 0.58 [0.16, 1.00] | 0.438 | 0.225 | 0.57 | 40 | -39.4% | 0.74 |
| sma_cross | XLI | 0.57 [0.21, 0.92] | 0.403 | 0.225 | 0.54 | 42 | -25.0% | 0.78 |
| sma_cross | XLK | 0.55 [0.17, 0.94] | 0.368 | 0.225 | 0.54 | 43 | -34.0% | 0.87 |
| sma_cross | IEF | 0.53 [0.16, 0.93] | 0.349 | 0.225 | 0.50 | 47 | -10.2% | 0.77 |

"근소"는 기준 개수로 본 표현이다. 가장 가까운 sma_cross·SPY도 DSR이 0.666으로 0.95와 거리가 꽤 있다.
CI 하한은 모두 0보다 크지만, 189개를 시도한 다중검정 보정을 견딜 만큼 높지는 않다.

그 밖의 ETF 근접 사례:
- **XLC** (adx_sma 1.14 / DSR 0.892, donchian 1.01 / 0.823, sma_cross 0.93 / 0.772, ts_momentum 0.81 / 0.671): Sharpe와 DSR은 높다. 하지만 OOS가 2021-06 이후 약 5.4년뿐이고 거래가 5~16회라서 `oos_trades`에서도 탈락했다. 표본이 짧아 신뢰하기 어렵다.
- **ts_momentum** (SPY 0.62, QQQ 0.62, XLI 0.62, GLD 0.72): DSR 외에 MDD 44~57%로 탈락했다.
- **stochastic·XLRE** (0.78 / DSR 0.68), **stochastic·SPY** (0.56): DSR 외에 PBO를 계산할 수 없어 보수적으로 탈락했다 (아래 참고).

### crypto_1d — 최소 2개 기준 미달 (DSR + PBO)

| 전략 | 종목 | OOS Sharpe [95% CI] | DSR | PBO | 2배 Sharpe | 거래 | MDD | IS Sharpe |
|---|---|---|---|---|---|---|---|---|
| macd | SOLUSDT | 1.31 [0.27, 2.28] | 0.759 | 0.511 | 1.27 | 44 | -32.9% | 1.63 |
| ts_momentum | BNBUSDT | 0.96 [-0.00, 1.87] | 0.521 | 0.367 | 0.88 | 53 | -21.8% | 1.15 |
| macd | BTCUSDT | 0.79 [-0.22, 1.76] | 0.382 | 0.511 | 0.74 | 56 | -27.4% | 1.00 |
| ts_momentum | DOGEUSDT | 0.77 [-0.57, 1.87] | 0.378 | 0.367 | 0.72 | 53 | -20.0% | 1.05 |
| macd | BNBUSDT | 0.75 [-0.18, 1.66] | 0.362 | 0.511 | 0.70 | 69 | -34.2% | 1.37 |

macd·SOLUSDT 하나만 CI 하한이 0보다 크다. 그러나 macd의 전략 PBO가 0.51이라 "SOL에서 잘 됐다"는 사실은 사후 선택일 가능성이 높다.
keltner(BNB 0.81, XRP 0.91, SOL 0.87)와 donchian(SOL 0.89, AVAX 0.79)은 Sharpe가 높다. 하지만 거래가 4~20회이고 PBO를 계산할 수 없으며, 상당수는 MDD도 40%를 넘는다.

### PBO 계산 불가에 대한 주의

ETF의 bollinger·keltner·rsi_reversion·stochastic과 크립토의 donchian·keltner·rsi_reversion·stochastic은
CSCV 반쪽 표본 중 일부에서 수익률 분산이 0이다(포지션이 없는 구간이 길다). 그래서 PBO가 NaN이고, 리포트 규칙대로 탈락 처리됐다.
이 전략들은 모두 DSR에서도 탈락하므로 PBO를 계산할 수 있었더라도 결론은 같다.

## 3. 시장별로 무엇이 통했고 무엇이 안 통했나

**미국 ETF (21종 × 9전략)**
- 비교적 통한 것: **추세추종 롱 편향**(sma_cross, adx_sma, ts_momentum, macd). 전략별 OOS Sharpe 중앙값은 sma_cross 0.43, macd·ts_momentum·adx_sma 각 0.30이다. 종목별로는 주식 대형 지수(SPY 0.44, QQQ 0.40), XLK, 그리고 GLD·IEF 같은 분산 자산이 위쪽이다. 9개 전략 모두 breadth가 86~95%라서 "대부분 종목에서 조금씩 양수"인 구조다.
- 안 통한 것: **평균회귀/밴드형**(bollinger 0.17, keltner 0.16), 그리고 원자재·부동산(DBC 0.08, XLRE -0.07, VNQ 0.16, XLB 0.13). 비용 민감도는 낮다: 2배 비용에서 Sharpe 변화 중앙값은 -0.02, 최악 -0.19다.
- 문제는 **크기**다. 최고 Sharpe 0.70은 30년 OOS에서 견고하지만(CI 하한 0.40) 189개를 시도한 뒤의 DSR 기준을 넘기엔 작다. 전략 대부분은 롱 보유의 대체재 수준이다.

**크립토 (Binance USDT-M 10종 × 9전략, 실제 펀딩비 반영)**
- 비교적 통한 것: **keltner(중앙값 0.64), macd(0.55), adx_sma(0.47), donchian(0.45)**. 종목별로는 BNB(0.65), AVAX(0.60), XRP(0.51)가 위쪽이다.
- 안 통한 것: **rsi_reversion(0.04), bollinger(0.06), stochastic(0.13), ts_momentum(0.15)**. LTCUSDT는 중앙값이 음수(-0.08)다. BTC·ETH는 0.20 안팎으로 하위권이다.
- Sharpe 수치 자체는 ETF보다 높지만 OOS가 약 3.2~4.2년(7~8개 창)으로 짧다. CI 폭이 2 안팎이고 거래 수가 적으며(중앙값 9.5~54) MDD가 크다(72/90 조합이 40% 초과).
- **전략별 PBO가 높다**: adx_sma 0.91, sma_cross 0.67, bollinger 0.56, macd 0.51, ts_momentum 0.37. "어느 종목에서 잘 되는가"가 기간에 따라 뒤집힌다는 뜻이다.
- **파라미터 선택이 불안정하다**: ts_momentum은 비용을 2배로 올렸더니 오히려 Sharpe가 올랐다(SOLUSDT 0.22 → 1.59, AVAXUSDT -0.08 → 0.97). 비용이 바뀌면 학습 창에서 고르는 파라미터가 바뀌고 OOS 결과가 크게 흔들린다는 뜻이다. ETF에서는 이런 역전이 최대 +0.06에 그쳤다.

## 4. IS 대비 OOS 성과 감소 (과최적화 정도)

IS Sharpe = 각 워크포워드 학습 창에서 선택한 파라미터의 학습 구간 Sharpe 평균.

| | IS Sharpe 중앙값 | OOS Sharpe 중앙값 | OOS/IS | OOS < IS 비율 | IS–OOS 상관 |
|---|---|---|---|---|---|
| us_etf_1d | 0.75 | 0.28 | 37% | 100% (189/189) | 0.68 |
| crypto_1d | 0.82 | 0.28 | 34% | 98% (88/90) | 0.61 |

전략별 중앙값 감소폭 (IS → OOS):

| 전략 | ETF IS → OOS | 크립토 IS → OOS |
|---|---|---|
| sma_cross | 0.72 → 0.43 (-0.28) | 0.77 → 0.31 (-0.46) |
| macd | 0.65 → 0.30 (-0.35) | 1.00 → 0.55 (-0.46) |
| ts_momentum | 0.65 → 0.30 (-0.35) | 0.96 → 0.15 (-0.81) |
| adx_sma | 0.93 → 0.30 (-0.63) | 0.97 → 0.47 (-0.49) |
| stochastic | 0.94 → 0.28 (-0.65) | 0.72 → 0.13 (-0.59) |
| donchian | 0.59 → 0.27 (-0.32) | 0.82 → 0.45 (-0.37) |
| rsi_reversion | 0.80 → 0.26 (-0.55) | 0.80 → 0.04 (-0.76) |
| bollinger | 0.78 → 0.17 (-0.61) | 0.69 → 0.06 (-0.63) |
| keltner | 0.65 → 0.16 (-0.49) | 1.05 → 0.64 (-0.41) |

- 학습 창 그리드 서치는 Sharpe를 체계적으로 2.5~3배 부풀린다. 감소폭이 작은 것은 파라미터 자유도가 낮은 단순 추세 전략(sma_cross, donchian)이고, 큰 것은 진입 조건이 많은 전략(adx_sma, stochastic, bollinger, rsi_reversion)이다.
- IS–OOS 상관(0.6~0.7)은 "파라미터 선택이 맞았다"는 뜻이 아니다. 대부분 종목 효과(추세가 강했던 자산은 IS·OOS 모두 높다)로 보인다. 같은 이유로 크립토의 전략별 PBO가 높게 나온다.

## 5. 3단계(페이퍼 트레이딩) 후보

**없음 (0개).** 사전 등록 기준을 모두 통과한 조합이 없고, 기준을 완화하지 않았다.
위 2절의 근소 탈락 조합(특히 sma_cross·SPY, adx_sma·GLD, sma_cross·QQQ)을 후보로 올리면 결과를 본 뒤 기준을 바꾸는 셈이므로 올리지 않는다.
이들을 다시 보려면 새 데이터(사전 등록 이후 기간)로 재검증하거나, CHANGELOG에 사유를 기록한 정식 기준 개정을 거쳐야 한다.

## 6. 보류한 config를 돌릴 가치가 있는가

공통 전제: DSR은 run 안의 시도 조합 수(n_trials)와 조합 간 Sharpe 분산이 커질수록 기준선(SR0)이 올라간다.
조합이 많은 run일수록 개별 조합이 넘어야 할 Sharpe가 높아진다.

- **crypto_4h — 낮음.** 1d에서 크립토가 탈락한 주원인은 DSR(필요 Sharpe 약 1.7~1.8), 높은 전략별 PBO, MDD다. 4h로 바꾸면 거래 수는 늘지만 나머지는 나아질 근거가 없다.
  - 데이터 기간이 같아서(Binance 선물 상장 이후) OOS 달력 길이는 늘지 않는다. 관측 수가 6배여도 연율 Sharpe가 같으면 DSR z값은 거의 그대로다.
  - 학습 창이 182.5일로 짧아져 파라미터 선택 노이즈가 더 커진다. 1d에서 이미 비용 2배에 Sharpe가 역전될 만큼 선택이 불안정했다.
  - 회전율이 올라가 비용 부담이 커진다.
  - 1d에서 상위였던 keltner·donchian의 "거래 부족"만 해소될 수 있지만, 이들은 DSR과 MDD에서도 탈락했다.
- **us_largecap_1d — 낮음, 결과가 나와도 해석하기 어렵다.** 유니버스가 2026-11 현재 대형주 30종이라 생존편향이 구조적으로 들어 있다(universe 파일에 명시). 통과 결과가 나와도 신뢰할 수 없다. 9전략 × 30종 = 270조합으로 n_trials가 ETF보다 많아 DSR 기준이 더 높아지고, 개별주 수익률은 분산이 커서 SR0도 올라간다. ETF 결과의 메시지("추세추종 롱 편향이 약하게 통한다")를 개별주로 확인하는 데 그칠 가능성이 높다. 굳이 돌린다면 point-in-time 구성종목 유니버스를 먼저 준비하는 편이 낫다.
- **ml_core (ml_lgbm, ETF: SPY·QQQ / 크립토: BTC·ETH) — 셋 중에서는 가장 정보 가치가 있지만, 기대는 낮다.**
  - 장점: 조합이 2개라 run 단위 n_trials가 작아 DSR 기준선이 낮다. 기존 규칙 전략들과 정보원이 다르다(피처 학습). ETF에서는 SPY·QQQ가 규칙 전략 기준 상위 종목이라 비교 기준도 분명하다.
  - 위험: 조합이 2개뿐이라 전략별 PBO(CSCV)가 사실상 의미 없고, breadth도 2종목 기준이다. ml_lgbm 내부의 하이퍼파라미터·피처 탐색은 n_trials에 잡히지 않아 DSR이 과대평가될 수 있다. 크립토 쪽(BTC·ETH)은 규칙 전략 기준으로도 하위권 종목이다.
  - 의견: 돌린다면 ml_core_etf(1배·2배)만 먼저 돌린다. 이번 1단계 n_trials(189)를 합산한 보수적 DSR로도 해석한다는 조건을 미리 정해 두는 것이 좋다. 그 조건을 바꾸려면 criteria.yaml 개정 절차를 따른다.

## 한계

- 유니버스는 현재 시점 종목 기준이라 생존편향이 있다(특히 크립토: 현재 상위 종목).
- DSR의 n_trials는 run 단위다. 두 시장 279개 조합과 각 조합 내부의 그리드 서치를 모두 합친 실제 탐색 규모는 더 크므로, 실제 DSR은 보고값보다 낮다.
- 과거 성과 ≠ 미래 수익. 리서치용 백테스트이며 투자 권유가 아니다.
