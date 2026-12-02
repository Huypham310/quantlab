# QuantLab architecture

This page expands the diagram in the [README](../README.md#architecture). Every number quoted here is measured and explained in the README sections linked below.

## Data flow

```mermaid
sequenceDiagram
    participant CB as Coinbase
    participant GW as Go gateway
    participant RS as Redis Stream "trades"
    participant CO as Consumer (group bars-1m)
    participant DB as TimescaleDB
    participant API as FastAPI
    participant WK as Celery worker
    participant UI as Next.js

    CB->>GW: matches channel (websocket)
    GW->>RS: XADD (capped ~500k entries)
    RS->>CO: XREADGROUP
    CO->>DB: upsert 1m bar (event time + 5 s grace)
    CO->>RS: XACK (only after the write)
    UI->>API: POST /backtests
    API-->>UI: 202 {job_id}
    API->>WK: queue task (Redis broker)
    WK->>DB: load bars
    WK-->>API: result / per-fold progress
    API-->>UI: WS /ws/jobs/{id}
    RS-->>API: live prints (WS /ws/trades/{symbol}, paper feed)
    API-->>UI: trades, paper account
```

## Components

| Component | Where | Role |
|---|---|---|
| Ingest CLI | `backend/src/quantlab/data` | Pulls Coinbase / Kraken candles, normalizes to one UTC bar frame with Polars, cleans it and upserts into `bars`. Re-runs only fetch newer bars. |
| Gateway | `gateway/` (Go) | Coinbase websocket to Redis Stream, exponential backoff with jitter, Prometheus metrics on `:9100`. |
| Consumer | `quantlab.stream` | Consumer-group reader that builds 1m bars on event time, counts duplicate trade ids once and acks after the write. Metrics on `:9102`. |
| Backtest engines | `quantlab.backtest` | Numba vectorized engine and an event-driven reference engine; same costs and no-trade band in both. |
| Research / ML | `quantlab.backtest.research`, `quantlab.model` | Walk-forward parameter selection; purged walk-forward LightGBM and LSTM with Optuna. |
| API | `quantlab.api` | FastAPI REST + WebSockets, request validation, `/metrics`. |
| Worker | `quantlab.worker` | Celery tasks for backtests and training, metrics on `:9101`. |
| Paper broker | `quantlab.paper` | In-memory account, pre-trade risk engine, fill model, fed by live prints or a replayed stream. |
| Dashboard | `web/` | Next.js App Router, TanStack Query, lightweight-charts. |
| Observability | `observability/` | Prometheus config (compose and host variants) and a provisioned Grafana dashboard. |

## Storage

- **TimescaleDB** (SQLite in tests and for quick local runs): one `bars` table keyed by (source, symbol, timeframe, ts); a hypertable on Postgres.
- **Redis**: the `trades` stream, plus the Celery broker and result backend.
- Reports from walk-forward and ML runs are written to `backend/reports/`.

## Failure behaviour

- **Gateway socket drops**: reconnect with backoff; a socket silent for a minute is treated as dead. Coinbase re-sends the last trade after a reconnect, so the consumer de-duplicates by trade id.
- **Consumer crash**: unacked messages stay pending and are replayed on restart; writing the same bar twice is a no-op. A live test killed the consumer mid-run and every complete minute still matched Coinbase's own candles (see [Live trade stream](../README.md#live-trade-stream)).
- **A target is down**: Prometheus shows it as `down`, the other Grafana panels keep working.
- **Bad API input**: rejected with `422` before anything is queued.
- **Paper risk limit**: an order that fails a check is rejected; a fill that would overshoot a position limit is clamped; the daily-loss kill switch cancels open orders and allows only reducing ones.

## Where to read more

- [Backtesting](../README.md#backtesting), [Strategies](../README.md#strategies-and-walk-forward-evaluation), [ML signals](../README.md#ml-signals)
- [API](../README.md#api), [Paper trading](../README.md#paper-trading), [Dashboard](../README.md#dashboard)
- [Observability](../README.md#observability), [Docker and CI](../README.md#docker-and-ci), [Testing](../README.md#testing)
