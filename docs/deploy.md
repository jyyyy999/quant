# 페이퍼 트레이딩 서버 운영

## 서버 구성

- Oracle Cloud `VM.Standard.E2.1.Micro` (x86, RAM 1 GB, 스왑 2 GB)
- Ubuntu 24.04, 서버 시간대 UTC
- 저장소 `~/quant`, Python 가상 환경 `~/quant/.venv`
- 읽기 전용 deploy key와 SSH 호스트 별칭 `github-quant`로 저장소를 clone합니다.

```bash
git clone git@github-quant:jyyyy999/quant.git ~/quant
```

환경 변수는 `~/quant/.env`에 저장하고 파일 권한은 `600`으로 설정합니다.
cron은 `set -a`를 켜고 `.env`를 불러와 변수들을 Python 프로세스에 전달합니다.
`APCA_API_BASE_URL`은 `https://paper-api.alpaca.markets`로 설정하고 `/v2`를 붙이지 마세요.

## cron

현재 인프라 테스트를 위해 `sma_cross` 전략을 `SPY`에 대해 `--dry-run`으로 실행합니다.
아래 일정은 서버 시간대인 UTC를 따릅니다.

```cron
0 22 * * 1-5 cd /home/ubuntu/quant && flock -n /tmp/quant-live.lock bash -c 'set -a; . ./.env; set +a; .venv/bin/python run.py live --strategy sma_cross --symbols SPY --dry-run' >> logs/live/cron.log 2>&1
```

## 업데이트와 로그 확인

서버에서 수동으로 `git pull`을 실행한 뒤 같은 구성으로 dry-run을 확인합니다.
cron에는 `git pull`을 넣지 않습니다.

```bash
cd ~/quant && git pull && bash -c 'set -a; . ./.env; set +a; .venv/bin/python run.py live --strategy sma_cross --symbols SPY --dry-run'
```

`git pull` 후 첫 실행에서 기존 `live.db`의 `fills` 테이블에 `reference_open`, `gap_bps`,
`execution_slippage_bps` 컬럼이 자동으로 추가됩니다 (없는 컬럼만 추가, 기존 행 보존). 백업이 필요하면 먼저
`cp live.db live.db.bak`을 실행하세요. 체결일 시가는 Alpaca 시세 API(`https://data.alpaca.markets`, 읽기 전용)에서
같은 API 키로 조회하므로 서버에서 이 호스트로 나가는 HTTPS가 허용되어야 합니다 (실패 시 yfinance로 대체).

예약 실행의 최근 로그 50줄은 다음 명령으로 확인합니다.

```bash
tail -50 ~/quant/logs/live/cron.log
```
