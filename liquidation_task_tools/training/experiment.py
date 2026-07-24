from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from liquidation_task_tools.constants import BYBIT_LIQUIDATION_DELAY_US, SECOND
from liquidation_task_tools.features import (
    BboRealizedVolatilityBpsLog,
    InstrumentId,
    LiquidationCountLog,
    LiquidationRecencyDecay,
    LiquidationTotalNotionalLog,
    TradeSide,
    TradeSideBboMidDeltaBps,
    TradeSideBboOrderFlowImbalance,
    TradeSideLiquidationImbalance,
    TradeSideLiquidationStrength,
    TradeSideQueueImbalance,
)
from liquidation_task_tools.labeling import calculate_model_pnl
from liquidation_task_tools.loaders import ParquetDataLoader

from .model_pipeline import FeatureSpec

HORIZONS_SEC = (30, 120, 300)
TARGET_MAX_HORIZON_SEC = max(HORIZONS_SEC)
MAX_FEATURE_LOOKBACK_SEC = TARGET_MAX_HORIZON_SEC + 1
MIN_TURNOVER_PER_DAY = 500_000.0
TRAIN_START = "2025-12-01"
TRAIN_END = "2026-02-01"
VALIDATION_START = "2026-02-01"
VALIDATION_END = "2026-03-01"


@dataclass(frozen=True)
class Instrument:
    name: str
    ticker: str
    bbo_key: str
    trades_key: str
    binance_liquidations_key: str
    bybit_liquidations_key: str
    bbo_path: str
    trades_path: str
    binance_liquidations_path: str
    bybit_liquidations_path: str


INSTRUMENTS = (
    Instrument(
        name="btcusdt",
        ticker="perp:btcusdt",
        bbo_key="binance_booktickers_btc",
        trades_key="binance_trades_btc",
        binance_liquidations_key="binance_liquidations_btc",
        bybit_liquidations_key="bybit_liquidations_btc",
        bbo_path="binance_booktickers/perp_btcusdt.parquet",
        trades_path="binance_trades/perp_btcusdt.parquet",
        binance_liquidations_path="binance_liquidations/perp_btcusdt.parquet",
        bybit_liquidations_path="bybit_liquidations/btcusdt.parquet",
    ),
    Instrument(
        name="ethusdt",
        ticker="perp:ethusdt",
        bbo_key="binance_booktickers_eth",
        trades_key="binance_trades_eth",
        binance_liquidations_key="binance_liquidations_eth",
        bybit_liquidations_key="bybit_liquidations_eth",
        bbo_path="binance_booktickers/perp_ethusdt.parquet",
        trades_path="binance_trades/perp_ethusdt.parquet",
        binance_liquidations_path="binance_liquidations/perp_ethusdt.parquet",
        bybit_liquidations_path="bybit_liquidations/ethusdt.parquet",
    ),
)
INSTRUMENT_BY_NAME = {instrument.name: instrument for instrument in INSTRUMENTS}
INSTRUMENT_BY_TICKER = {
    ticker: instrument
    for instrument in INSTRUMENTS
    for ticker in (instrument.ticker, instrument.name)
}

DEFAULT_INSTRUMENT = INSTRUMENTS[0]

FAST_WINDOWS_SEC = {30: 5, 120: 15, 300: 30}
BYBIT_FAST_WINDOWS_SEC = {30: 10, 120: 30, 300: 60}


def resolve_data_root() -> Path:
    candidates = (
        Path.cwd() / "liquidation_task" / "data",
        Path.cwd() / "data",
        Path.cwd().parent / "liquidation_task" / "data",
        Path.cwd().parent / "data",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("could not find liquidation task data directory")


def to_utc_ts_sec(date_str: str) -> int:
    return int(
        datetime.strptime(date_str, "%Y-%m-%d")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def format_utc(ts_us: int) -> str:
    return datetime.fromtimestamp(ts_us / SECOND, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def horizon_index(horizon_sec: int) -> int:
    try:
        return HORIZONS_SEC.index(horizon_sec)
    except ValueError as exc:
        raise ValueError(f"unsupported horizon: {horizon_sec}") from exc


def make_datafiles_for_instrument(
    data_root: Path,
    instrument_name: str,
) -> list[ParquetDataLoader.Datafile]:
    try:
        instrument = INSTRUMENT_BY_NAME[instrument_name]
    except KeyError as exc:
        raise ValueError(f"unsupported instrument: {instrument_name}") from exc
    return [
        ParquetDataLoader.Datafile(instrument.bbo_key, str(data_root / instrument.bbo_path)),
        ParquetDataLoader.Datafile(
            instrument.binance_liquidations_key,
            str(data_root / instrument.binance_liquidations_path),
        ),
        ParquetDataLoader.Datafile(
            instrument.trades_key,
            str(data_root / instrument.trades_path),
        ),
        ParquetDataLoader.Datafile(
            instrument.bybit_liquidations_key,
            str(data_root / instrument.bybit_liquidations_path),
        ),
    ]


def make_loader(
    datafiles: list[ParquetDataLoader.Datafile],
    chunk_sec: int,
    since_ts_sec: int,
    until_ts_sec: int,
    *,
    bbo_key: str = DEFAULT_INSTRUMENT.bbo_key,
    binance_liq_key: str = DEFAULT_INSTRUMENT.binance_liquidations_key,
    bybit_liq_key: str = DEFAULT_INSTRUMENT.bybit_liquidations_key,
) -> ParquetDataLoader:
    return ParquetDataLoader(
        datafiles,
        chunk_sec,
        ParquetDataLoader.InputTimeScale.sec,
        since=since_ts_sec,
        until=until_ts_sec,
        lookback_by_name={
            bbo_key: MAX_FEATURE_LOOKBACK_SEC,
            binance_liq_key: MAX_FEATURE_LOOKBACK_SEC,
            bybit_liq_key: MAX_FEATURE_LOOKBACK_SEC,
        },
        lookahead_by_name={bbo_key: TARGET_MAX_HORIZON_SEC},
    )


def make_instrument_loader(
    data_root: Path,
    instrument: Instrument,
    chunk_sec: int,
    since_ts_sec: int,
    until_ts_sec: int,
) -> ParquetDataLoader:
    return make_loader(
        make_datafiles_for_instrument(data_root, instrument.name),
        chunk_sec,
        since_ts_sec,
        until_ts_sec,
        bbo_key=instrument.bbo_key,
        binance_liq_key=instrument.binance_liquidations_key,
        bybit_liq_key=instrument.bybit_liquidations_key,
    )


def build_sample_weights(
    chunk: dict[str, pl.DataFrame],
    trades_key: str = DEFAULT_INSTRUMENT.trades_key,
) -> np.ndarray:
    trades = chunk[trades_key]
    notionals = (
        trades["price"].to_numpy().astype(np.float64)
        * trades["amount"].to_numpy().astype(np.float64)
    )
    return np.minimum(notionals, 100_000.0).astype(np.float32)


def build_regression_target_builder(
    horizon_sec: int,
    trades_key: str = DEFAULT_INSTRUMENT.trades_key,
    bbo_key: str = DEFAULT_INSTRUMENT.bbo_key,
) -> Callable[[dict[str, pl.DataFrame]], np.ndarray]:
    tau_idx = horizon_index(horizon_sec)

    def build_target(chunk: dict[str, pl.DataFrame]) -> np.ndarray:
        stats = calculate_model_pnl(
            chunk[trades_key],
            chunk[bbo_key],
            horizons_sec=HORIZONS_SEC,
        )
        target = -np.asarray(stats["trade_pnl"][:, tau_idx], dtype=np.float32)
        valid = np.asarray(stats["valid_mask"][:, tau_idx], dtype=bool)
        return np.where(valid, target, np.nan).astype(np.float32, copy=False)

    return build_target


def _feature_spec(feature, source_map: dict[str, str], **params) -> FeatureSpec:
    return FeatureSpec(feature=feature, source_map=source_map, params=params)


def build_feature_specs(
    horizon_sec: int,
    *,
    trades_key: str = DEFAULT_INSTRUMENT.trades_key,
    bbo_key: str = DEFAULT_INSTRUMENT.bbo_key,
    binance_liq_key: str = DEFAULT_INSTRUMENT.binance_liquidations_key,
    bybit_liq_key: str = DEFAULT_INSTRUMENT.bybit_liquidations_key,
) -> list[FeatureSpec]:
    if horizon_sec not in HORIZONS_SEC:
        raise ValueError(f"unsupported horizon: {horizon_sec}")

    horizon_us = horizon_sec * SECOND
    fast_sec = FAST_WINDOWS_SEC[horizon_sec]
    fast_us = fast_sec * SECOND
    bybit_fast_sec = BYBIT_FAST_WINDOWS_SEC[horizon_sec]
    bybit_fast_us = bybit_fast_sec * SECOND
    trades_source = {"trades": trades_key}
    bbo_source = {"bbo": bbo_key, "trades": trades_key}
    binance_source = {"liquidations": binance_liq_key, "trades": trades_key}
    bybit_source = {"liquidations": bybit_liq_key, "trades": trades_key}

    def binance(feature, window_us: int) -> FeatureSpec:
        return _feature_spec(feature, binance_source, window_us=window_us)

    def bybit(feature, window_us: int) -> FeatureSpec:
        return _feature_spec(
            feature,
            bybit_source,
            window_us=window_us,
            timestamp_shift_us=BYBIT_LIQUIDATION_DELAY_US,
        )

    return [
        _feature_spec(InstrumentId(), trades_source),
        _feature_spec(TradeSide(), trades_source),
        binance(
            TradeSideLiquidationStrength(
                f"binance_trade_side_liquidation_strength_{horizon_sec}s"
            ),
            horizon_us,
        ),
        binance(
            TradeSideLiquidationImbalance(
                f"binance_trade_side_liquidation_imbalance_{horizon_sec}s"
            ),
            horizon_us,
        ),
        binance(
            TradeSideLiquidationStrength(
                f"binance_trade_side_liquidation_strength_{fast_sec}s"
            ),
            fast_us,
        ),
        binance(
            LiquidationTotalNotionalLog(
                f"binance_liquidation_total_notional_log_{horizon_sec}s"
            ),
            horizon_us,
        ),
        binance(
            LiquidationCountLog(
                f"binance_liquidation_count_log_{horizon_sec}s"
            ),
            horizon_us,
        ),
        bybit(
            TradeSideLiquidationStrength(
                f"bybit_trade_side_liquidation_strength_{bybit_fast_sec}s"
            ),
            bybit_fast_us,
        ),
        bybit(
            TradeSideLiquidationImbalance(
                f"bybit_trade_side_liquidation_imbalance_{bybit_fast_sec}s"
            ),
            bybit_fast_us,
        ),
        bybit(
            LiquidationTotalNotionalLog(
                f"bybit_liquidation_total_notional_log_{horizon_sec}s"
            ),
            horizon_us,
        ),
        bybit(
            LiquidationRecencyDecay(
                f"bybit_liquidation_recency_decay_{bybit_fast_sec}s"
            ),
            bybit_fast_us,
        ),
        _feature_spec(TradeSideQueueImbalance(), bbo_source, window_us=fast_us),
        _feature_spec(
            TradeSideBboOrderFlowImbalance(
                f"trade_side_bbo_ofi_depth_norm_{fast_sec}s"
            ),
            bbo_source,
            window_us=fast_us,
        ),
        _feature_spec(
            TradeSideBboMidDeltaBps(f"trade_side_bbo_mid_delta_{fast_sec}s"),
            bbo_source,
            window_us=fast_us,
        ),
        _feature_spec(
            TradeSideBboMidDeltaBps(
                f"trade_side_bbo_mid_delta_{horizon_sec}s"
            ),
            bbo_source,
            window_us=horizon_us,
        ),
        _feature_spec(
            BboRealizedVolatilityBpsLog(
                f"bbo_realized_volatility_log_{horizon_sec}s"
            ),
            bbo_source,
            window_us=horizon_us,
        ),
    ]


def feature_names(feature_specs: Sequence[FeatureSpec]) -> list[str]:
    return [spec.feature.name for spec in feature_specs]


def schema_fingerprint(names: Sequence[str]) -> str:
    payload = json.dumps(list(names), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()
