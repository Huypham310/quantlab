# QuantLab

[![CI](https://github.com/Huypham310/quantlab/actions/workflows/ci.yml/badge.svg)](https://github.com/Huypham310/quantlab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Go](https://img.shields.io/badge/go-gateway-00ADD8)
![License](https://img.shields.io/badge/license-MIT-green)

A backtesting and paper-trading platform for crypto: market data ingestion, a live trade stream, two backtest engines that must agree, walk-forward research with ML signals, a job-based API, a paper broker with pre-trade risk checks, a web dashboard and Prometheus / Grafana monitoring. Everything uses free public data and runs locally (Docker Compose, no paid services, no API keys).

## Features

- **Market data**: Coinbase and Kraken candles cleaned with Polars and upserted into a TimescaleDB hypertable, cross-checked between exchanges ([Market data](#market-data)).
- **Live trade stream**: a Go gateway writes Coinbase trades into a Redis Stream; a Python consumer builds 1-minute bars with at-least-once delivery ([Live trade stream](#live-trade-stream)).
- **Backtesting**: Numba vectorized engine plus an event-driven reference engine, fees, slippage and a no-trade band ([Backtesting](#backtesting)).
- **Research**: four strategy families, volatility targeting and walk-forward evaluation ([Strategies](#strategies-and-walk-forward-evaluation)).
- **ML signals**: LightGBM and LSTM with purged walk-forward validation and Optuna tuning ([ML signals](#ml-signals)).
- **API**: FastAPI + WebSockets, Celery jobs with per-fold progress ([API](#api)).
- **Paper trading**: in-memory broker with 7 pre-trade risk checks and a daily-loss kill switch ([Paper trading](#paper-trading)).
- **Dashboard**: Next.js app with live candles, backtest runner and paper order ticket ([Dashboard](#dashboard)).
- **Observability**: Prometheus metrics from every process and a provisioned Grafana dashboard ([Observability](#observability)).
- **Docker and CI**: one `docker compose up` for the whole stack, GitHub Actions for lint, tests, e2e and image builds ([Docker and CI](#docker-and-ci), [Testing](#testing)).

## Architecture

```mermaid
flowchart LR
    CB[Coinbase REST + WebSocket]
    KR[Kraken REST]

    subgraph Ingest
        ING[ingest CLI<br/>Polars clean + upsert]
    end

    subgraph Stream
        GW[Go gateway]
        RS[(Redis Stream<br/>trades)]
        CONS[Python consumer<br/>1m bars]
    end

    DB[(TimescaleDB<br/>bars)]

    subgraph Backend
        API[FastAPI<br/>REST + WebSockets]
        CEL[Celery worker]
        BT[Backtest engines<br/>Numba + event-driven]
        ML[Walk-forward ML<br/>LightGBM / LSTM]
        PAPER[Paper broker<br/>+ risk checks]
    end

    WEB[Next.js dashboard]

    subgraph Monitoring
        PROM[Prometheus]
        GRAF[Grafana]
    end

    CB --> ING
    KR --> ING
    ING --> DB
    CB -- matches channel --> GW --> RS --> CONS --> DB
    DB --> API
    API -- queue jobs --> CEL
    CEL --> BT
    CEL --> ML
    BT --> DB
    ML --> DB
    RS -- live prints --> PAPER
    API --- PAPER
    RS -- WS /ws/trades --> API
    API <-- REST + WS --> WEB

    API -. /metrics .-> PROM
    GW -. /metrics .-> PROM
    CEL -. /metrics .-> PROM
    CONS -. /metrics .-> PROM
    PROM --> GRAF
```

More detail on each hop is in [docs/architecture.md](docs/architecture.md).

## Design decisions

- **Two backtest engines instead of one.** The fast vectorized engine is only trusted because a slow, structurally look-ahead-free event-driven engine produces the same equity curve (relative difference 1e-14) and a Hypothesis test checks the compiled code against a plain-Python twin.
- **Event time and ack-after-write in the stream.** Bars are built from the trade's own timestamp with a grace period, and a message is acked only after its bar is stored, so a crashed consumer replays instead of losing data. Writing a bar twice is a no-op.
- **Walk-forward and purged splits only.** Parameters and models are always chosen on a past window and scored on the next unseen one; the 24 rows before every split are dropped so overlapping labels can't leak. In-sample numbers are shown only to demonstrate how misleading they are.
- **Costs are part of the result.** Every number includes fees and slippage, and the ML table also shows the pre-cost figures, because that gap is the main finding.
- **Long jobs go through Celery.** The API validates a request, queues it, and returns `202` with a job id; progress arrives over a WebSocket, so a slow training run never blocks a request.
- **Risk limits hold by construction.** The paper broker checks the worst case (position plus every open order) before accepting an order and clamps a fill that would overshoot, then property tests try to break that with random order sequences.
- **Metrics where the event happens.** Counters and histograms are incremented in the code path they describe, with route templates as labels so cardinality stays bounded.
- **Small, local infrastructure.** SQLite and fakeredis keep the tests dependency-free; TimescaleDB, Redis, Prometheus and Grafana run in Docker for the real stack.

## Quick start

```bash
cp .env.example .env              # optional: every variable has a default
docker compose up -d --build      # whole stack, see "Docker and CI"
```

Then open the dashboard at <http://localhost:3000>, the API docs at <http://localhost:8000/docs> and Grafana at <http://localhost:3001>. To run the pieces on the host instead, follow the commands in each section below. For how the stack is built and checked see [Docker and CI](#docker-and-ci), [Testing](#testing) and [Observability](#observability).

## Market data

Crypto only, from two exchanges' public APIs (no keys):

| Source | Endpoint | History |
| --- | --- | --- |
| Coinbase Exchange | `/products/{id}/candles` | full history, 300 candles per request (paged) |
| Kraken | `/0/public/OHLC` | latest 720 candles, used to cross-check Coinbase |

On 20 days of BTC-USD hourly bars the two exchanges' closes differ by 0.008% on average.

Every source is converted to one canonical bar frame (Polars, UTC timestamps), cleaned (sorted, duplicates and impossible candles dropped, gaps counted but never forward-filled), and upserted into a `bars` table that becomes a TimescaleDB hypertable on Postgres. Re-running an ingest only fetches bars newer than what's stored.

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -e "backend[dev]"
docker compose up -d timescaledb
cd backend
python -m quantlab.data.ingest --symbols BTC-USD,ETH-USD --timeframe 1h --days 365
# or without Docker:
python -m quantlab.data.ingest --db sqlite:///quantlab.db --days 60
```

## Live trade stream

```
Coinbase websocket ──> Go gateway ──XADD──> Redis Stream "trades" ──XREADGROUP──> Python consumer ──> bars (1m)
   (matches channel)    reconnect w/ backoff     capped ~500k entries     consumer group "bars-1m"      source "coinbase-ws"
```

- **Gateway** (`gateway/`, Go): subscribes to Coinbase's `matches` channel, normalizes each trade (taker side, UTC ms timestamp), and appends it to a capped Redis Stream. Dropped connections are retried with exponential backoff and jitter; a socket with no data for a minute counts as dead.
- **Consumer** (`quantlab.stream`, Python): reads the stream through a consumer group and builds 1-minute OHLCV bars on **event time** (the trade's own timestamp), with a 5 s grace period for out-of-order trades. Duplicate trade ids (Coinbase re-sends the last trade after every reconnect) are counted once.
- **At-least-once**: a message is acked only after the bar it belongs to is written. If the consumer dies, its unacked trades stay pending and are replayed on restart; writing the same bar twice is a no-op.

```bash
docker compose up -d redis timescaledb
cd gateway && go build -o bin/gateway ./cmd/gateway && ./bin/gateway -products BTC-USD,ETH-USD
cd backend && python -m quantlab.stream.consumer
python -m quantlab.stream.check --symbol BTC-USD   # stream bars vs Coinbase's own 1m candles
```

Checked live on BTC-USD and ETH-USD for 10 minutes (about 3,600 trades), with the consumer **killed with `Stop-Process -Force` halfway and restarted 40 s later**: every complete minute came out identical (open, high, low, close and volume) to Coinbase's REST 1m candles, including the minutes around the crash. The only difference was the first minute, which is partial because the gateway started mid-minute.

## Backtesting

Two engines that must agree:

- **Vectorized** (Numba `@njit`): `weights[t]` is decided at the close of bar t from data up to t and earns the move from t to t+1, so a signal can't trade on the bar it was computed from. The held weight drifts with the price between bars (fixed units, like a real account), and fees + slippage are charged on |target - held weight|.
- **Event-driven**: the strategy gets one bar at a time as a read-only view of the history and trades units against cash. It is slow, but structurally can't look ahead, so it's the reference.

On a 3,000-bar random walk with an SMA crossover (long/short, 15 bps costs) the two equity curves match to a relative 1e-14, and a Hypothesis test checks the compiled engine against a plain-Python twin on random prices and weights.

Throughput (`python -m quantlab.backtest.bench`, one core):

| Engine | Bars | Time | Bars/s |
|---|---:|---:|---:|
| Numba vectorized | 1,000,000 | 10 ms | ~100 M |
| Plain Python loop | 1,000,000 | 0.71 s | 1.4 M |
| Event-driven | 50,000 | 0.21 s | 0.24 M |

Numba is ~70x faster than the same loop in Python, which is what makes parameter sweeps and walk-forward runs cheap.

```bash
python -m quantlab.data.ingest --symbols BTC-USD,ETH-USD --timeframe 1h --days 1095
python -m quantlab.backtest.run --symbol BTC-USD --fast 24 --slow 168
```

Baseline result, 3 years of hourly BTC-USD (26,270 bars, Nov 2023 - Nov 2026), 10 bps fee + 5 bps slippage:

| | Total return | CAGR | Sharpe | Max drawdown | Trades |
|---|---:|---:|---:|---:|---:|
| SMA 24/168, long or flat | -10.9% | -3.8% | 0.04 | 57.1% | 254 |
| Buy and hold | +121.6% | +30.4% | 0.80 | 53.9% | 1 |

A textbook trend rule loses to holding once costs are paid, which is the bar the strategies and models below have to clear.

## Strategies and walk-forward evaluation

`quantlab.backtest.strategies` has four rule families, each a function of past closes only (a test shocks future prices and checks no past weight moves):

| Strategy | Rule | Parameter grid |
|---|---|---|
| `sma_cross` | long while the fast SMA is above the slow one | fast 12/24/48, slow 96/168/336 |
| `momentum` | long while the price is above where it was N bars ago | N = 24 ... 720 |
| `donchian` | long on a new N-bar high, out on a new N-bar low | N = 48 ... 720 |
| `zscore_reversion` | long below -k sigma of the rolling mean, short above +k, flat at the mean | window 24/72/168, k 1.5/2/2.5 |

Each can be wrapped in **volatility targeting** (scale the position to a 30% annualized target from the last week of returns, capped at 1x) and is traded with a **no-trade band**: the engine only rebalances when the held weight drifts more than 0.10 from the target. Without the band, the volatility-scaled versions rebalanced a sliver every hour (8,000-15,000 trades in two years); with it they trade 120-580 times.

**Walk-forward**: parameters are chosen on a rolling 1-year window by Sharpe, then traded on the next 3 months, and the out-of-sample pieces are stitched into one curve. "IS" below is the flattering number: the best parameters picked on the whole history and scored on the same bars.

```bash
python -m quantlab.backtest.research --symbol ETH-USD
```

Out of sample Nov 2024 - Nov 2026 (17,510 hourly bars), 15 bps per trade:

| | BTC IS Sharpe | BTC WF Sharpe | BTC WF return | ETH IS Sharpe | ETH WF Sharpe | ETH WF return | ETH WF max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| sma_cross | 0.09 | -0.33 | -24.8% | 0.50 | -0.71 | -55.7% | 71.8% |
| momentum | -0.10 | -0.92 | -45.1% | 1.00 | **0.66** | **+46.6%** | 47.5% |
| donchian | 0.64 | -0.33 | -26.0% | 1.30 | 0.05 | -12.6% | 61.0% |
| donchian + vol target | 0.50 | -0.39 | -20.1% | 0.50 | **0.53** | **+20.3%** | **32.8%** |
| zscore_reversion | -0.06 | -0.58 | -42.1% | -0.28 | -0.86 | -70.0% | 77.6% |
| buy and hold | | 0.36 | +12.7% | | 0.27 | -7.5% | 69.2% |

What this says:

- **In-sample numbers lie.** ETH Donchian looks like a Sharpe 1.30 strategy with hindsight; traded walk-forward it is 0.05.
- **Nothing beats holding BTC** out of sample after costs; on ETH, momentum and volatility-targeted Donchian do, with roughly half of buy-and-hold's drawdown for the latter.
- **Volatility targeting mostly buys smaller drawdowns**, not higher returns.

These are the baselines the ML signals below have to beat.

## ML signals

`quantlab.model` predicts the sign of the next 24-hour return from 19 backward-looking features (returns over 1 h - 1 week, realized volatility and its ratio, z-scores against 1-day / 1-week means, position in the 24 h range, volume z-score, hour / weekday as sin-cos):

- **Purged walk-forward:** same rolling 1-year train / 3-month test windows as above. A label covers 24 bars, so the 24 rows before every boundary (train -> validation -> test) are dropped; otherwise the model trains on returns that overlap the test period. A test checks every fold's last training label ends before its validation and test rows.
- **LightGBM**, tuned per fold with Optuna (TPE, 20 trials, early stopping on validation log loss) over a deliberately regularized space (4-32 leaves, at least 50 rows per leaf).
- **LSTM** (PyTorch, 1 layer) over the last 48 bars of standardized features, tuned per fold with Optuna (6 trials: hidden 16/32/64, learning rate, dropout), early stopping on validation loss.
- P(up) is averaged over the last 12 hours and traded long-only (long when > 0.5), through the same Numba backtester and 15 bps costs.

```bash
pip install -e "backend[dev,ml]"
python -m quantlab.model.run --symbol ETH-USD --model lstm --trials 6
```

Out of sample Nov 2024 - Nov 2026 (17,341 bars; starts a week later than the table above because of the feature warm-up, which changes buy-and-hold noticeably for BTC):

| | AUC | Rank IC | Sharpe | Return | Sharpe before costs | Return before costs | Position changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC LightGBM | 0.501 | +0.003 | -0.35 | -34.2% | 0.24 | +3.8% | 304 |
| BTC LSTM | 0.520 | +0.030 | -0.35 | -30.7% | **0.48** | **+23.3%** | 384 |
| BTC buy and hold | | | 0.22 | -0.5% | | | 1 |
| ETH LightGBM | 0.515 | +0.013 | -0.82 | -71.1% | -0.33 | -50.2% | 362 |
| ETH LSTM | 0.538 | +0.061 | -0.24 | -38.2% | **0.46** | **+22.6%** | 457 |
| ETH buy and hold | | | 0.08 | -28.3% | | | 1 |

What this says:

- **LightGBM finds nothing** (AUC 0.50-0.52). Its splits lean on volatility features (1-week realized vol is 20-32% of the gain), which predict how much the price moves, not which way.
- **The LSTM has a small real edge** (AUC 0.52-0.54, positive rank IC on both coins): before costs it beats buy-and-hold on both, with a Sharpe around 0.47.
- **Costs eat all of it.** 380-460 full position changes in two years at 15 bps each is a 57-69% drag, more than the edge. The fix is to trade less (a wider dead zone around 0.5, longer smoothing, sizing by confidence), but choosing those on this out-of-sample period would be fitting to it, so that is left as future work on a separate validation period.

Reports with per-fold parameters and metrics are written to `backend/reports/`.

## API

FastAPI for requests, Celery (Redis broker + result backend) for anything that takes more than a moment:

```bash
uvicorn quantlab.api.app:app --port 8000
celery -A quantlab.worker worker --loglevel info --pool solo     # --pool solo on Windows
```

| Endpoint | What |
|---|---|
| `GET /health` | API + database check |
| `GET /symbols` | stored symbol / timeframe pairs with bar counts and date range (cached 5 s) |
| `GET /bars/{symbol}?timeframe=1h&limit=500&end=...` | newest N bars, oldest first |
| `GET /strategies` | strategy library with parameters and walk-forward grids |
| `POST /backtests` | queue a backtest (strategy + params, vol target, no-trade band, costs) -> `202 {job_id}` |
| `POST /models/train` | queue a walk-forward LightGBM / LSTM training run -> `202 {job_id}` |
| `GET /jobs/{id}` | `PENDING` / `STARTED` / `PROGRESS` (folds done so far) / `SUCCESS` (result) / `FAILURE` (error) |
| `GET /metrics` | Prometheus metrics (see [Observability](#observability)) |
| `WS /ws/jobs/{id}` | pushes the job status whenever it changes, closes when it's done |
| `WS /ws/trades/{symbol}?since=$` | live trades for one symbol, read straight from the gateway's Redis Stream |

- Requests are validated before anything is queued: unknown strategies, unknown or missing strategy parameters, out-of-range costs or bands are a `422`, not a job that fails later.
- The training job reports progress per walk-forward fold (`PROGRESS` with each fold's AUC / IC), so the dashboard can show it live over the job WebSocket.
- Equity curves come back downsampled to at most 500 points; NaNs (e.g. AUC of a one-class fold) become `null`.
- Tests run the whole flow in-process: Celery in eager mode with an in-memory result backend, SQLite for the bars, fakeredis for the trade stream.

**Load:** `python -m quantlab.api.loadtest` simulates clients opening a chart (80% "last 500 hourly bars", 20% symbol / strategy lists). One uvicorn worker on the laptop, TimescaleDB in Docker:

| Concurrent clients | p50 | p95 | Throughput |
|---:|---:|---:|---:|
| 10 | 46 ms | 91 ms | 204 req/s |
| 48 (4 client processes) | 235 ms | 310 ms | ~200 req/s |

A single request for 500 bars takes ~10 ms (3.4 ms of it is the SQL round trip into Docker), so one Python worker tops out around 200 req/s and extra clients just queue. Two things learned measuring this: a single-process `httpx` load generator saturates at about the same rate, so the client has to be spread over several processes before the numbers mean anything; and the 500-bar pydantic models I suspected cost only 0.9 ms, while caching `/symbols` (a full-table `GROUP BY`) took it from 17 ms to 1.3 ms. Scaling further means more uvicorn workers behind a Linux host (multi-worker uvicorn on Windows stalled requests in my runs).

## Paper trading

`quantlab.paper.PaperBroker` is an in-memory account (cash, positions, open orders, fills) that trades against live prints from the gateway's Redis Stream (`QUANTLAB_PAPER_LIVE=1` runs the feed inside the API) or a replayed stream.

**Pre-trade risk checks** (`quantlab.paper.risk`), all against the worst case of the current position plus every open order on the same side filling:

| Check | Default |
|---|---|
| allowed symbols | BTC-USD, ETH-USD |
| max notional per order | $5,000 (market orders checked at last + 1%) |
| max position per symbol | $20,000 |
| max gross leverage | 2x equity |
| order rate | 120 per sliding minute |
| limit price band | within 5% of the last trade |
| daily loss kill switch | at -5%: cancel open orders, only reducing orders allowed |

**Fill model:** market orders fill on the next print plus 5 bps slippage; a limit that's marketable on arrival takes the print (never worse than its limit); a resting limit fills at its own price when the market trades through it; 10 bps fees on every fill. If a market order would still overshoot the position limit (the price jumped between check and fill), the fill is clamped and the rest cancelled, so the limit holds by construction.

Endpoints: `POST /paper/orders`, `GET /paper/orders?status=`, `DELETE /paper/orders/{id}`, `GET /paper/account`.

**Testing it properly took three rounds:**

1. A Hypothesis property test throws random sequences of market / limit orders, cancels and price jumps of up to +/-25% at the broker and checks that no position-growing fill ever exceeds the limit and that cash and positions are exactly what the fills say. A mutation check (disabling the fill clamp) showed the first version **couldn't fail**: order sizes in raw coins got almost everything rejected and Hypothesis kept lists short, so positions never got near the limit. Sizing orders relative to the limit and requiring at least 20 actions fixed that; the mutant is now caught within seconds.
2. The stronger test then found a real accounting bug: buying back a short whose notional was above the limit only because the price had run up counted as a "breach". Only fills that *grow* a position can breach now.
3. The replay below found the other one: marketable limit orders were filling *at their limit*, paying up to 2% above the market every time, which made a random trader bleed equity and trip the kill switch every hour.

```text
$ python -m quantlab.paper.replay --ticks 5000000     # ~5.8 days of 100 ms prints, two symbols
5,000,000 ticks, 50,228 orders, 29,424 fills in 8.8 s; breaches: 0, sessions stopped by the kill switch: 37
submit: p50 4.1 us, p99 17.1 us | on_trade: p50 0.8 us, p99 2.0 us
    40,653  accepted
     6,421  daily loss limit hit: only reducing orders allowed
     2,504  position limit
       650  gross leverage limit
```

The replay trader is random and over-active on purpose (the loss limit resets every simulated hour), so it trips every check; the point is that over 50,000 orders and rare 3-8% jumps no limit was breached, and a risk check plus bookkeeping takes ~4 µs.

## Dashboard

Next.js app in `web/` (App Router, TanStack Query, TradingView lightweight-charts):

```bash
# terminal 1: API (CORS allows localhost:3000 by default)
cd backend && uvicorn quantlab.api.app:app --reload --port 8000

# terminal 2: UI
cd web && cp .env.local.example .env.local && npm install && npm run dev
```

| page | what |
|---|---|
| `/` Live | hourly candles + last print from `WS /ws/trades/{symbol}` |
| `/backtest` | pick a strategy, start a Celery job, follow `WS /ws/jobs/{id}` |
| `/paper` | account snapshot, market order ticket, open-order cancel |

`QUANTLAB_CORS_ORIGINS` (comma-separated) overrides the allowed browser origins.

## Observability

Prometheus + Grafana run in Docker next to the apps (see [Docker and CI](#docker-and-ci)) and scrape them by compose service name (`api:8000`, `gateway:9100`, `worker:9101`, `consumer:9102`). To keep the apps on the host instead, start Prometheus with `PROMETHEUS_CONFIG=./observability/prometheus.host.yml`: that file scrapes through `host.docker.internal` (the compose file adds it as an `extra_hosts` entry, so it works on Windows and Linux).

```bash
# apps on the host (use the host Prometheus config, see above)
export PROMETHEUS_CONFIG=./observability/prometheus.host.yml
docker compose up -d redis timescaledb prometheus grafana
uvicorn quantlab.api.app:app --port 8000                          # API:      :8000/metrics
cd gateway && go run ./cmd/gateway                                # gateway:  :9100/metrics
celery -A quantlab.worker worker --pool solo                      # worker:   :9101/metrics
python -m quantlab.stream.consumer                                # consumer: :9102/metrics
```

- Grafana: <http://localhost:3001>, login `admin` / `admin` (local demo only; set `GRAFANA_ADMIN_PASSWORD` in `.env` to change it). The Prometheus datasource and the **QuantLab overview** dashboard are provisioned from `observability/grafana/`, nothing to click.
- Prometheus: <http://localhost:9090> (Status > Targets shows which processes it can reach). Scrapes every 5 s, keeps 7 days.
- A target that isn't running just shows as `down`; the other panels keep working. With the host Prometheus config, if Windows asks about the firewall for the Go gateway or Python on first run, allow private networks, otherwise the container can't reach the host.

| Metric | Type | Meaning |
|---|---|---|
| `quantlab_http_request_duration_seconds` | histogram | API latency by `method`, `route` template and `status` (websockets and `/metrics` itself are skipped) |
| `quantlab_paper_equity_usd`, `_cash_usd`, `_fees_paid_usd` | gauge | paper account, read from the broker at scrape time |
| `quantlab_paper_open_orders`, `quantlab_paper_orders{status}` | gauge | resting orders, and all orders by status |
| `quantlab_paper_killed` | gauge | 1 while the daily-loss kill switch is on |
| `quantlab_paper_limit_breaches` | gauge | fills that pushed a position past its limit, must be 0 |
| `quantlab_jobs_submitted_total{kind}` | counter | backtest / train jobs queued through the API |
| `quantlab_jobs_total{task,status}`, `quantlab_job_duration_seconds` | counter, histogram | Celery tasks finished by outcome, and how long they took (worker process) |
| `quantlab_gateway_trades_written_total`, `_trades_failed_total` | counter | trades appended to Redis / lost to a failed write |
| `quantlab_gateway_reconnects_total` | counter | Coinbase websocket drops |
| `quantlab_gateway_last_trade_timestamp_seconds` | gauge | timestamp of the last trade, `time() - x` is the feed lag |
| `quantlab_gateway_redis_write_seconds`, `_channel_backlog` | histogram, gauge | XADD latency, and trades waiting between socket reader and writer |
| `quantlab_consumer_{messages,trades,duplicates,late,invalid,bars_written}_total` | counter | stream consumer outcomes per entry |
| `quantlab_consumer_open_bars` | gauge | 1m bars still inside the grace period |

Dashboard rows:

- **Overview**: scrape targets up (5 when everything runs), API p95, 5xx ratio, kill switch state.
- **API**: requests per second by route, p50 / p95 / p99, status codes (422 = bad input, 404 = unknown symbol), and p95 per route to spot the slow endpoint.
- **Paper trading**: equity and cash curve, orders by status (a growing `rejected` line means the risk engine is saying no), open orders, fees, and the breach counter that should never leave 0.
- **Go gateway**: trades per second written vs failed, feed lag (grows when the socket is quiet or dead), reconnects in the last hour, XADD p95 and channel backlog.
- **Stream consumer and jobs**: consumer throughput (late = arrived after its minute closed, duplicates = reconnect replays), bars written, and Celery job outcomes and p95 duration.

Only the paper gauges are computed at scrape time; everything else is incremented where the event happens. Route labels use the matched template (`/bars/{symbol}`), so cardinality stays bounded no matter how many symbols or job ids are requested.

## Docker and CI

Every part of the stack has a Dockerfile and `docker-compose.yml` wires them to TimescaleDB and Redis:

| Service | Image | Port | What |
|---|---|---|---|
| `timescaledb`, `redis` | upstream images | 5432, 6379 | storage and the trade stream (health-checked) |
| `migrate` | `backend/Dockerfile` | - | one-shot: creates the `bars` table / hypertable, the others wait for it |
| `api` | `backend/Dockerfile` | 8000 | FastAPI + WebSockets (`/health` is its healthcheck) |
| `worker` | `backend/Dockerfile` | - | Celery worker for backtest / train jobs |
| `consumer` | `backend/Dockerfile` | - | trades stream -> 1m bars |
| `gateway` | `gateway/Dockerfile` | - | Go gateway, Coinbase websocket -> Redis Stream |
| `web` | `web/Dockerfile` | 3000 | Next.js dashboard (standalone build) |
| `prometheus`, `grafana` | upstream images | 9090, 3001 | scrape the services by name, provisioned dashboard |

```bash
cp .env.example .env              # optional: every variable has a default
docker compose up -d --build      # first build takes a few minutes
docker compose ps                 # api shows "healthy" once the database answers
```

Then open the dashboard at <http://localhost:3000>, the API docs at <http://localhost:8000/docs> and Grafana at <http://localhost:3001> (`admin` / `admin`). The gateway needs outbound internet (public Coinbase feed, no key) and the first minute bars show up a minute after it starts. `docker compose down` stops everything and keeps the data volumes, `down -v` wipes them.

Things worth knowing:

- Inside the compose network the apps use `redis://redis:6379/0` and `timescaledb:5432`; compose builds those URLs from the `POSTGRES_*` variables, so the `localhost` URLs in `.env.example` only matter when you run the apps on the host. Infra only: `docker compose up -d timescaledb redis prometheus grafana`.
- `NEXT_PUBLIC_API_URL` is inlined into the browser bundle at build time, so it is a build arg of the `web` image (default `http://localhost:8000`, the address your browser uses, not the container name). Change it in `.env` and rebuild.
- The backend image has no LightGBM / torch by default, which keeps it at ~1 GB instead of several. `train` jobs need them: set `BACKEND_EXTRAS=ml` in `.env` and rebuild (torch comes from the CPU wheel index). Backtests and everything else work without.
- Images run as a non-root user, use multi-stage builds, and have `.dockerignore` files so tests, `node_modules` and virtualenvs stay out of the build context. Sizes: backend ~970 MB, web ~320 MB, gateway ~29 MB.
- Prometheus scrapes `api:8000`, `gateway:9100`, `worker:9101`, `consumer:9102` (not published on the host). After `up`, Status > Targets shows five `up` targets.

### CI

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`, on free `ubuntu-latest` runners only. The jobs run in parallel, the image build waits for them.

| Job | Steps |
|---|---|
| `backend` | `pip install -e ".[dev,ml]"` (CPU torch), `ruff check`, `pytest --cov` (140 tests) |
| `gateway` | `go vet`, `go test -race` (14 tests) |
| `web` | `npm ci`, `next lint`, vitest (4 tests), `next build` |
| `e2e` | `playwright install --with-deps chromium`, 21 Playwright specs (API mocked), report uploaded on failure |
| `docker` | builds the three images with Buildx + GitHub Actions layer cache (nothing is pushed), `docker compose config` |

Running the same checks one after the other on my laptop (warm caches, no installs) takes about two minutes: ruff 0.4 s, pytest 48 s, go 6.5 s, lint 6.7 s, vitest 3 s, `next build` 30 s, Playwright 20 s. On a hosted runner the installs (torch, `npm ci`, Chromium) and the image builds add a few minutes, but since the jobs run in parallel the wall time is set by the slowest chain, not the sum. The live run history is on the [Actions tab](https://github.com/Huypham310/quantlab/actions/workflows/ci.yml).

## Testing

| Suite | Tool | Tests | Needs |
|---|---|---:|---|
| Backend | pytest (+ Hypothesis) | 140 (14 of them property-based) | nothing: SQLite, fakeredis, mocked HTTP |
| Gateway | `go test` | 14 | nothing: fake sockets, miniredis |
| Web unit | vitest | 4 | nothing |
| Web end-to-end | Playwright (Chromium) | 21 | nothing: every API call and WebSocket is mocked |

Backend line coverage is 93% (`pytest --cov=quantlab`).

```bash
cd backend && pytest -q                      # all backend tests
cd backend && pytest tests/test_properties.py --hypothesis-show-statistics
cd gateway && go test ./...
cd web && npm test                           # vitest
cd web && npx playwright install chromium    # once
cd web && npm run e2e                        # starts `next dev` on :3100 by itself
```

**Property tests.** Hypothesis generates the inputs and checks invariants instead of fixed examples: the Numba engine vs its Python twin, the paper risk engine never breaching a limit, the trade aggregator under reordering, the no-trade band in both engines, plus (`tests/test_properties.py`):

- request schemas: a limit order has a price iff it is a limit order, qty / price must be positive (NaN included), cost / band / date-range bounds, and the caps on training requests
- bar cleaning: whatever comes in, the output is sorted, unique, `low <= open, close <= high`, `low > 0`, `volume >= 0`, and cleaning twice changes nothing
- bar store: valid bars survive upsert -> load unchanged, and a second upsert is a no-op
- metrics: every metric is finite, `0 <= max drawdown <= 1`, drawdown ignores the equity scale, and a flat account has all-zero risk numbers

The first run of the metrics property found a real bug: CAGR of a window of a few hours overflowed to `inf`. It is now computed in log space and capped, with a regression test.

**End-to-end.** `web/e2e/` drives the real Next.js pages in Chromium. `page.route()` answers every REST call and `page.routeWebSocket()` fakes the trade and job sockets, so the specs need no database, Redis or running API and take 10-25 s in parallel (the first run includes compiling the pages):

- `live.spec.ts`: candles render, last print from the socket, symbol switch refetches, empty history, API error
- `backtest.spec.ts`: strategy list from the API, run posts the right body and shows metrics, job socket moves PENDING to SUCCESS, 422 and FAILURE messages
- `paper.spec.ts`: account cards, kill-switch banner, order ticket body, risk rejection, 422, cancelling an open order
- `nav.spec.ts`: links, active highlight, brand link, back button

## License

MIT, see [LICENSE](LICENSE).
