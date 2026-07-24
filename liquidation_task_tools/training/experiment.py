from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from liquidation_task_tools.constants import BYBIT_LIQUIDATION_DELAY_US, SECOND
from liquidation_task_tools.features import (
    BboRealizedVolBps,
    BboVolRegimeRatio,
    LiqudationClusterCount,
    LiqudationClusterTotalNotional,
    LiquidationRecencyDecay,
    TradeSide,
    TradeSideBboOrderFlowImbalance,
    TradeSideFlowImbalance,
    TradeSideLiquidationImbalance,
    TradeSideLiquidationStrength,
    TradeSideLiquidationToTradeFlowRatio,
)
from liquidation_task_tools.labeling import calculate_model_pnl
from liquidation_task_tools.loaders import ParquetDataLoader

from .model_pipeline import FeatureSpec

BINANCE_BTC_BBO = "binance_booktickers_btc"
BINANCE_BTC_LIQ = "binance_liquidations_btc"
BINANCE_BTC_TRADES = "binance_trades_btc"
BINANCE_ETH_BBO = "binance_booktickers_eth"
BINANCE_ETH_LIQ = "binance_liquidations_eth"
BINANCE_ETH_TRADES = "binance_trades_eth"
BYBIT_BTC_LIQ = "bybit_liquidations_btc"
BYBIT_ETH_LIQ = "bybit_liquidations_eth"

PARQUET_NAMES = [
    BINANCE_BTC_BBO,
    BINANCE_BTC_LIQ,
    BINANCE_BTC_TRADES,
    BYBIT_BTC_LIQ,
]

HORIZONS_SEC = (30, 120, 300)
TARGET_MAX_HORIZON_SEC = max(HORIZONS_SEC)
MAX_FEATURE_LOOKBACK_SEC = 301
MIN_TURNOVER_PER_DAY = 500_000.0


@dataclass(frozen=True)
class Experiment:
    name: str


class TimeProgressBar:
    def __init__(self, label: str, start_ts_us: int, end_ts_us: int, chunk_sec: int, width: int = 32):
        self.label = label
        self.start_ts_us = start_ts_us
        self.end_ts_us = end_ts_us
        self.chunk_us = chunk_sec * SECOND
        self.width = width
        self.total_us = max(self.end_ts_us - self.start_ts_us, 1)
        self.total_hours = self.total_us / SECOND / 3600.0
        self.total_chunks = max(1, math.ceil(self.total_us / self.chunk_us))

    def _render(self, chunks_done: int) -> None:
        current_ts_us = min(self.start_ts_us + chunks_done * self.chunk_us, self.end_ts_us)
        elapsed_us = max(0, current_ts_us - self.start_ts_us)
        pct = 100.0 * elapsed_us / self.total_us
        done_width = min(self.width, max(0, int(round(self.width * pct / 100.0))))
        bar = "#" * done_width + "-" * (self.width - done_width)
        elapsed_hours = elapsed_us / SECOND / 3600.0
        msg = (
            f"\r{self.label:<18} [{bar}] {pct:6.2f}% | "
            f"{elapsed_hours:7.1f}/{self.total_hours:7.1f}h | "
            f"chunks {min(chunks_done, self.total_chunks):>4}/{self.total_chunks:<4}"
        )
        print(msg, end="", flush=True)

    def start(self) -> None:
        self._render(0)

    def update(self, chunks_done: int) -> None:
        self._render(chunks_done)

    def finish(self) -> None:
        self._render(self.total_chunks)
        print()


def resolve_data_root() -> Path:
    candidates = (
        Path.cwd() / "liquidation_task_tools" / "data",
        Path.cwd() / "liquidation_task" / "data",
        Path.cwd() / "data",
        Path.cwd().parent / "liquidation_task_tools" / "data",
        Path.cwd().parent / "liquidation_task" / "data",
        Path.cwd().parent / "data",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find data directory in known locations")


def to_utc_ts_sec(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def format_utc(ts_us: int) -> str:
    dt = datetime.fromtimestamp(ts_us / SECOND, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def horizon_index(horizon_sec: int) -> int:
    try:
        return HORIZONS_SEC.index(horizon_sec)
    except ValueError as exc:
        raise ValueError(f"Unsupported horizon: {horizon_sec}") from exc


def selected_experiments(selection: str) -> list[Experiment]:
    experiments = [Experiment(name="core")]
    if selection == "all":
        return experiments
    return [experiment for experiment in experiments if experiment.name == selection]


def build_sample_weights(
    chunk: dict[str, pl.DataFrame],
    trades_key: str = BINANCE_BTC_TRADES,
) -> np.ndarray:
    trades = chunk[trades_key]
    notionals = (trades["price"] * trades["amount"]).to_numpy().astype(np.float32)
    return np.minimum(notionals, 100_000.0)


def build_regression_target_builder(
    horizon_sec: int,
    trades_key: str = BINANCE_BTC_TRADES,
    bbo_key: str = BINANCE_BTC_BBO,
) -> Callable[[dict[str, pl.DataFrame]], np.ndarray]:
    tau_idx = horizon_index(horizon_sec)

    def build_target(chunk: dict[str, pl.DataFrame]) -> np.ndarray:
        stats = calculate_model_pnl(
            chunk[trades_key],
            chunk[bbo_key],
            horizons_sec=HORIZONS_SEC,
        )
        target = -np.asarray(stats["trade_pnl"][:, tau_idx], dtype=np.float32)
        valid_mask = np.asarray(stats["valid_mask"][:, tau_idx], dtype=bool)
        return np.where(valid_mask, target, np.nan).astype(np.float32, copy=False)

    return build_target


def make_datafiles(data_root: Path) -> list[ParquetDataLoader.Datafile]:
    return make_datafiles_for_instrument(data_root, "btcusdt")


def make_datafiles_for_instrument(data_root: Path, instrument_name: str) -> list[ParquetDataLoader.Datafile]:
    layouts = {
        "btcusdt": (
            [BINANCE_BTC_BBO, BINANCE_BTC_LIQ, BINANCE_BTC_TRADES, BYBIT_BTC_LIQ],
            [
                "binance_booktickers/perp_btcusdt.parquet",
                "binance_liquidations/perp_btcusdt.parquet",
                "binance_trades/perp_btcusdt.parquet",
                "bybit_liquidations/btcusdt.parquet",
            ],
        ),
        "ethusdt": (
            [BINANCE_ETH_BBO, BINANCE_ETH_LIQ, BINANCE_ETH_TRADES, BYBIT_ETH_LIQ],
            [
                "binance_booktickers/perp_ethusdt.parquet",
                "binance_liquidations/perp_ethusdt.parquet",
                "binance_trades/perp_ethusdt.parquet",
                "bybit_liquidations/ethusdt.parquet",
            ],
        ),
    }
    try:
        names, rel_paths = layouts[instrument_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported instrument: {instrument_name}") from exc
    return [
        ParquetDataLoader.Datafile(name, str(data_root / rel_path))
        for name, rel_path in zip(names, rel_paths, strict=True)
    ]


def make_loader(
    datafiles: list[ParquetDataLoader.Datafile],
    chunk_sec: int,
    since_ts_sec: int,
    until_ts_sec: int,
    *,
    bbo_key: str = BINANCE_BTC_BBO,
    binance_liq_key: str = BINANCE_BTC_LIQ,
    bybit_liq_key: str = BYBIT_BTC_LIQ,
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


def _fs(feature, source_map: dict[str, str], window_us: int | None = None, **params) -> FeatureSpec:
    feature_params = dict(params)
    if window_us is not None:
        feature_params["window_sec"] = window_us
    return FeatureSpec(feature=feature, source_map=source_map, params=feature_params)


def _w(sec: int) -> int:
    return sec * SECOND


# Curated 12-feature set: existing liquidation.py features remain the core, with
# fast flow / OFI features added for the short-horizon adverse-selection signal.
CORE_FEATURE_WINDOWS: dict[int, dict[str, int]] = {
    30: {
        "binance_fast": 5,
        "binance_horizon": 30,
        "bybit_fast": 10,
        "bybit_horizon": 30,
        "trade_flow": 5,
        "ofi": 5,
        "vol_regime": 5,
    },
    120: {
        "binance_fast": 15,
        "binance_horizon": 120,
        "bybit_fast": 30,
        "bybit_horizon": 120,
        "trade_flow": 15,
        "ofi": 15,
        "vol_regime": 15,
    },
    300: {
        "binance_fast": 30,
        "binance_horizon": 300,
        "bybit_fast": 60,
        "bybit_horizon": 300,
        "trade_flow": 30,
        "ofi": 30,
        "vol_regime": 30,
    },
}


def build_feature_specs(
    horizon_sec: int,
    *,
    trades_key: str = BINANCE_BTC_TRADES,
    bbo_key: str = BINANCE_BTC_BBO,
    binance_liq_key: str = BINANCE_BTC_LIQ,
    bybit_liq_key: str = BYBIT_BTC_LIQ,
) -> list[FeatureSpec]:
    def binance_liq_fs(feature, window_us: int) -> FeatureSpec:
        return _fs(
            feature,
            {"liquidations": binance_liq_key, "trades": trades_key},
            window_us=window_us,
        )

    def bybit_liq_fs(feature, window_us: int) -> FeatureSpec:
        return _fs(
            feature,
            {"liquidations": bybit_liq_key, "trades": trades_key},
            window_us=window_us,
            timestamp_shift_us=BYBIT_LIQUIDATION_DELAY_US,
        )

    def bbo_fs(feature, window_us: int) -> FeatureSpec:
        return _fs(
            feature,
            {"bbo": bbo_key, "trades": trades_key},
            window_us=window_us,
        )

    def trade_fs(feature, window_us: int | None = None) -> FeatureSpec:
        return _fs(feature, {"trades": trades_key}, window_us=window_us)

    w = CORE_FEATURE_WINDOWS[horizon_sec]
    h = horizon_sec

    return [
        trade_fs(TradeSide()),
        binance_liq_fs(
            TradeSideLiquidationStrength(name=f"binance_trade_side_liquidation_strength_{h}s"),
            _w(w["binance_horizon"]),
        ),
        binance_liq_fs(
            TradeSideLiquidationImbalance(name=f"binance_trade_side_liquidation_imbalance_{h}s"),
            _w(w["binance_horizon"]),
        ),
        binance_liq_fs(
            TradeSideLiquidationStrength(
                name=f"binance_trade_side_liquidation_strength_{w['binance_fast']}s"
            ),
            _w(w["binance_fast"]),
        ),
        binance_liq_fs(
            LiqudationClusterTotalNotional(name=f"binance_liquidation_total_notional_log_{h}s"),
            _w(w["binance_horizon"]),
        ),
        binance_liq_fs(
            LiqudationClusterCount(name=f"binance_liquidation_count_log_{h}s"),
            _w(w["binance_horizon"]),
        ),
        bybit_liq_fs(
            TradeSideLiquidationStrength(
                name=f"bybit_trade_side_liquidation_strength_{w['bybit_fast']}s"
            ),
            _w(w["bybit_fast"]),
        ),
        bybit_liq_fs(
            TradeSideLiquidationImbalance(
                name=f"bybit_trade_side_liquidation_imbalance_{w['bybit_fast']}s"
            ),
            _w(w["bybit_fast"]),
        ),
        bybit_liq_fs(
            LiqudationClusterTotalNotional(name=f"bybit_liquidation_total_notional_log_{h}s"),
            _w(w["bybit_horizon"]),
        ),
        bybit_liq_fs(
            LiquidationRecencyDecay(
                name=f"bybit_liquidation_recency_decay_{w['bybit_fast']}s"
            ),
            _w(w["bybit_fast"]),
        ),
        binance_liq_fs(
            TradeSideLiquidationToTradeFlowRatio(
                name=f"binance_trade_side_liquidation_to_trade_flow_ratio_{h}s"
            ),
            _w(w["binance_horizon"]),
        ),
        bybit_liq_fs(
            TradeSideLiquidationToTradeFlowRatio(
                name=f"bybit_trade_side_liquidation_to_trade_flow_ratio_{w['bybit_fast']}s"
            ),
            _w(w["bybit_fast"]),
        ),
        trade_fs(
            TradeSideFlowImbalance(name=f"trade_side_flow_imbalance_{w['trade_flow']}s"),
            _w(w["trade_flow"]),
        ),
        bbo_fs(
            TradeSideBboOrderFlowImbalance(
                name=f"trade_side_bbo_order_flow_imbalance_{w['ofi']}s"
            ),
            _w(w["ofi"]),
        ),
        bbo_fs(
            BboVolRegimeRatio(name=f"bbo_vol_regime_ratio_{w['vol_regime']}s"),
            _w(w["vol_regime"]),
        ),
        bbo_fs(
            BboRealizedVolBps(name=f"bbo_realized_vol_bps_log_{h}s"),
            _w(h),
        ),
    ]


def filter_feature_specs(
    feature_specs: Sequence[FeatureSpec],
    feature_names: Sequence[str],
) -> list[FeatureSpec]:
    by_name = {spec.feature.name: spec for spec in feature_specs}
    missing = [name for name in feature_names if name not in by_name]
    if missing:
        raise ValueError(
            "Pool features are missing from build_feature_specs(): "
            + ", ".join(missing)
        )
    return [by_name[name] for name in feature_names]


def load_pool_feature_specs(pool_dir: Path, horizon_sec: int) -> list[FeatureSpec]:
    from .disk_dataset import parse_column_description

    _, feature_names = parse_column_description(pool_dir / "train.cd")
    return filter_feature_specs(build_feature_specs(horizon_sec), feature_names)
