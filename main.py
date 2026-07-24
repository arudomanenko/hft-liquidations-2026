from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

# Переиспользуем postprocess-хелперы для alpha-scan eval.
from liquidation_task_tools.training.postprocess import (
    eval_days,
    select_eligible_rows,
    worst_first_cumulatives,
)
from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.labeling import calculate_model_pnl
from liquidation_task_tools.training import FeatureSpec, RegressionPipeline
from liquidation_task_tools.training.feature_importance import save_feature_importance
from liquidation_task_tools.training.experiment import (
    BINANCE_BTC_BBO,
    BINANCE_BTC_LIQ,
    BINANCE_BTC_TRADES,
    BINANCE_ETH_BBO,
    BINANCE_ETH_LIQ,
    BINANCE_ETH_TRADES,
    BYBIT_BTC_LIQ,
    BYBIT_ETH_LIQ,
    HORIZONS_SEC,
    MIN_TURNOVER_PER_DAY,
    TimeProgressBar,
    build_feature_specs,
    build_regression_target_builder,
    build_sample_weights,
    format_utc,
    make_datafiles_for_instrument,
    make_loader,
    resolve_data_root,
    to_utc_ts_sec,
)

# Совместная модель BTC+ETH на диске: материализация фич -> quantized Pool ->
# ОДИН fit с early stopping. Заменяет чанковый partial_fit (наслаивание деревьев).
from disk_training import fit_disk_model_multi

TRAIN_UNTIL = "2026-02-01"
TRAIN_DAYS = 62
VAL_DAYS = 28
TRAIN_CHUNK_HOURS = 1
VAL_CHUNK_HOURS = 1
MAX_FILTER_FRACTION = 0.50
ALPHA_STEP = 0.01  # плотность скана alpha (1%)
MODEL_DIR = Path("artifacts/regression")
POOL_DIR = MODEL_DIR / "pools"
EXPERIMENT = "core"
MODEL_TYPE = "catboost_disk"

ITERATIONS = 2000
DEPTH = 6
LEARNING_RATE = 0.03
LOSS_FUNCTION = "RMSE"
RANDOM_SEED = 42
THREAD_COUNT = 3
BORDER_COUNT = 254
OD_WAIT = 100

# ---------------------------------------------------------------------------
# Инструменты универса. Каждый инструмент задаёт ключи фреймов в чанке
# (как их раздаёт make_datafiles / loader) для трейдов и BBO.
# ---------------------------------------------------------------------------
INSTRUMENTS = [
    {
        "name": "btcusdt",
        "symbol": "perp:btcusdt",
        "trades_key": BINANCE_BTC_TRADES,
        "bbo_key": BINANCE_BTC_BBO,
        "binance_liq_key": BINANCE_BTC_LIQ,
        "bybit_liq_key": BYBIT_BTC_LIQ,
    },
    {
        "name": "ethusdt",
        "symbol": "perp:ethusdt",
        "trades_key": BINANCE_ETH_TRADES,
        "bbo_key": BINANCE_ETH_BBO,
        "binance_liq_key": BINANCE_ETH_LIQ,
        "bybit_liq_key": BYBIT_ETH_LIQ,
    },
]

MODEL_PARAMS = {
    "loss_function": LOSS_FUNCTION,
    "iterations": ITERATIONS,
    "depth": DEPTH,
    "learning_rate": LEARNING_RATE,
    "random_seed": RANDOM_SEED,
    "thread_count": THREAD_COUNT,
    "border_count": BORDER_COUNT,
    "od_wait": OD_WAIT,
    "use_best_model": True,
    "allow_writing_files": False,
    "verbose": 200,
}


# ---------------------------------------------------------------------------
# Пайплайн только для вычисления фич/таргета/весов (без модели).
# ---------------------------------------------------------------------------
def _make_feature_pipeline(
    feature_specs: list[FeatureSpec],
    data_loader,
    horizon_sec: int,
    instrument: dict,
) -> RegressionPipeline:
    target_builder = build_regression_target_builder(
        horizon_sec,
        trades_key=instrument["trades_key"],
        bbo_key=instrument["bbo_key"],
    )
    sample_weight_builder = lambda chunk, ik=instrument["trades_key"]: build_sample_weights(
        chunk, trades_key=ik
    )
    try:
        return RegressionPipeline(
            model=None,
            feature_specs=feature_specs,
            data_loader=data_loader,
            target_builder=target_builder,
            sample_weight_builder=sample_weight_builder,
        )
    except TypeError:
        from disk_training import DiskCatBoostModel
        return RegressionPipeline(
            model=DiskCatBoostModel(None),
            feature_specs=feature_specs,
            data_loader=data_loader,
            target_builder=target_builder,
            sample_weight_builder=sample_weight_builder,
        )


def _build_loader(datafiles, chunk_sec, from_ts_sec, until_ts_sec, instrument):
    return make_loader(
        datafiles,
        chunk_sec,
        from_ts_sec,
        until_ts_sec,
        bbo_key=instrument["bbo_key"],
        binance_liq_key=instrument["binance_liq_key"],
        bybit_liq_key=instrument["bybit_liq_key"],
    )


def _feature_specs_for_instrument(horizon_sec: int, instrument: dict) -> list[FeatureSpec]:
    return build_feature_specs(
        horizon_sec,
        trades_key=instrument["trades_key"],
        bbo_key=instrument["bbo_key"],
        binance_liq_key=instrument["binance_liq_key"],
        bybit_liq_key=instrument["bybit_liq_key"],
    )


# ---------------------------------------------------------------------------
# Мультиинструментный eval: собираем предсказания/PnL/веса по ВСЕМ инструментам,
# конкатенируем и подбираем alpha на объединённом наборе. Переиспользует
# worst_first_cumulatives / select_eligible_rows / eval_days из postprocess.
# ---------------------------------------------------------------------------
def _collect_predictions_instrument(
    model,
    feature_specs,
    loader,
    instrument,
    tau_idx,
    horizon_sec,
    on_chunk=None,
):
    pipeline = _make_feature_pipeline(feature_specs, loader, horizon_sec, instrument)
    pipeline._model = model

    scores_parts, pnl_parts, valid_parts, weights_parts = [], [], [], []
    loader.reset()
    try:
        for chunk_idx, chunk in enumerate(loader, start=1):
            scores = np.asarray(
                pipeline.predict_chunk(chunk, proba=False), dtype=np.float32
            ).reshape(-1)
            stats = calculate_model_pnl(
                chunk[instrument["trades_key"]],
                chunk[instrument["bbo_key"]],
                horizons_sec=HORIZONS_SEC,
            )
            scores_parts.append(scores)
            pnl_parts.append(np.asarray(stats["trade_pnl"][:, tau_idx], dtype=np.float32))
            valid_parts.append(np.asarray(stats["valid_mask"][:, tau_idx], dtype=bool))
            weights_parts.append(
                build_sample_weights(chunk, trades_key=instrument["trades_key"]).astype(
                    np.float32, copy=False
                )
            )
            if on_chunk is not None:
                on_chunk(chunk_idx)
    finally:
        loader.reset()

    return (
        np.concatenate(scores_parts),
        np.concatenate(pnl_parts),
        np.concatenate(valid_parts),
        np.concatenate(weights_parts),
    )


def evaluate_multi(
    model,
    data_root: Path,
    chunk_sec,
    valid_from_ts_sec,
    valid_until_ts_sec,
    horizon_sec,
    tau_idx,
    experiment_name,
    max_filter_fraction,
    alpha_step,
) -> pl.DataFrame:
    all_scores, all_pnl, all_w = [], [], []
    total_days = 0.0

    for inst in INSTRUMENTS:
        datafiles = make_datafiles_for_instrument(data_root, inst["name"])
        feature_specs = _feature_specs_for_instrument(horizon_sec, inst)
        loader = _build_loader(
            datafiles, chunk_sec, valid_from_ts_sec, valid_until_ts_sec, inst
        )
        scores, pnl, valid, weights = _collect_predictions_instrument(
            model, feature_specs, loader, inst, tau_idx, horizon_sec,
        )
        s, p, w = select_eligible_rows(scores, pnl, valid, weights, horizon_sec)
        all_scores.append(s)
        all_pnl.append(p)
        all_w.append(w)
        total_days = max(total_days, eval_days(loader))

    scores = np.concatenate(all_scores)
    pnl = np.concatenate(all_pnl)
    weights = np.concatenate(all_w)

    (cum_w, cum_wpnl, total_w, total_wpnl, pnl_all) = worst_first_cumulatives(
        scores, pnl, weights
    )

    n = scores.shape[0]
    rows = []
    max_drop = int(np.floor(max_filter_fraction * n))
    step = max(1, int(np.floor(alpha_step * n)))
    drops = list(range(0, max_drop + 1, step))
    if drops[-1] != max_drop:
        drops.append(max_drop)

    for k in drops:
        kept_w = total_w - cum_w[k]
        kept_wpnl = total_wpnl - cum_wpnl[k]
        if kept_w <= 0:
            continue
        pnl_kept = kept_wpnl / kept_w
        # PnL в bps относительно нотионала-веса (как у тебя в отчёте — bps).
        score_bps = (pnl_kept - pnl_all) * 1e4
        kept_turnover_per_day = kept_w / total_days
        rows.append(
            {
                "experiment": experiment_name,
                "horizon_sec": horizon_sec,
                "alpha": k / n,
                "n_dropped": k,
                "n_kept": n - k,
                "pnl_all_bps": pnl_all * 1e4,
                "pnl_kept_bps": pnl_kept * 1e4,
                "score_bps": score_bps,
                "kept_turnover_per_day": kept_turnover_per_day,
            }
        )

    return pl.DataFrame(rows)


def _save_pipeline_artifacts(
    output_dir, experiment_name, horizon_sec, feature_specs, val_result,
    model_path, feature_importance_path, feature_importance_plot_path,
    train_start_ts_us, train_end_ts_us, val_start_ts_us, val_end_ts_us,
    pool_dir, fit_info,
):
    val_results_path = output_dir / f"{experiment_name}_{horizon_sec}s_val.csv"
    metadata_path = output_dir / f"{experiment_name}_{horizon_sec}s.json"

    val_result.write_csv(val_results_path)

    best_row = (
        val_result
        .filter(pl.col("kept_turnover_per_day") >= MIN_TURNOVER_PER_DAY)
        .sort("score_bps", descending=True)
        .head(1)
    )
    best_summary = best_row.to_dicts()[0] if best_row.height > 0 else None

    metadata = {
        "experiment": experiment_name,
        "horizon_sec": horizon_sec,
        "model_type": MODEL_TYPE,
        "model_path": str(model_path),
        "pool_dir": str(pool_dir),
        "val_results_path": str(val_results_path),
        "feature_importance_path": str(feature_importance_path),
        "feature_importance_plot_path": str(feature_importance_plot_path),
        "instruments": [inst["symbol"] for inst in INSTRUMENTS],
        "train_window": {"start": format_utc(train_start_ts_us), "end": format_utc(train_end_ts_us)},
        "validation_window": {"start": format_utc(val_start_ts_us), "end": format_utc(val_end_ts_us)},
        "feature_names": [spec.feature.name for spec in feature_specs],
        "n_features": len(feature_specs),
        "model_params": MODEL_PARAMS,
        "fit_info": fit_info,
        "best_summary": best_summary,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return val_results_path, metadata_path


def main() -> None:
    train_until_ts_sec = to_utc_ts_sec(TRAIN_UNTIL)
    train_from_ts_sec = train_until_ts_sec - TRAIN_DAYS * 24 * 60 * 60
    valid_from_ts_sec = train_until_ts_sec
    valid_until_ts_sec = valid_from_ts_sec + VAL_DAYS * 24 * 60 * 60

    train_chunk_sec = TRAIN_CHUNK_HOURS * 60 * 60
    val_chunk_sec = VAL_CHUNK_HOURS * 60 * 60

    data_root = resolve_data_root()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    POOL_DIR.mkdir(parents=True, exist_ok=True)

    all_results: list[pl.DataFrame] = []

    for tau_idx, horizon_sec in enumerate(HORIZONS_SEC):
        feature_specs = _feature_specs_for_instrument(horizon_sec, INSTRUMENTS[0])
        feature_names = [spec.feature.name for spec in feature_specs]
        pool_dir = POOL_DIR / f"{EXPERIMENT}_{horizon_sec}s"

        print(f"\n=== Experiment={EXPERIMENT} horizon={horizon_sec}s ===")
        print("Instruments:", [i["symbol"] for i in INSTRUMENTS])

        # --- train/val пары (pipeline, loader) по каждому инструменту ---
        train_pairs, val_pairs = [], []
        train_loader_ref = None
        val_loader_ref = None
        for inst in INSTRUMENTS:
            inst_datafiles = make_datafiles_for_instrument(data_root, inst["name"])
            inst_specs = _feature_specs_for_instrument(horizon_sec, inst)
            tr_loader = _build_loader(
                inst_datafiles, train_chunk_sec, train_from_ts_sec, train_until_ts_sec, inst
            )
            va_loader = _build_loader(
                inst_datafiles, val_chunk_sec, valid_from_ts_sec, valid_until_ts_sec, inst
            )
            train_pairs.append(
                (_make_feature_pipeline(inst_specs, tr_loader, horizon_sec, inst), tr_loader)
            )
            val_pairs.append(
                (_make_feature_pipeline(inst_specs, va_loader, horizon_sec, inst), va_loader)
            )
            train_loader_ref = train_loader_ref or tr_loader
            val_loader_ref = val_loader_ref or va_loader

        print("Training window:", format_utc(train_loader_ref.data_start_ts), "->", format_utc(train_loader_ref.data_end_ts))
        print("Validation window:", format_utc(val_loader_ref.data_start_ts), "->", format_utc(val_loader_ref.data_end_ts))
        print("Pool dir:", pool_dir)

        # --- Материализация (BTC+ETH в один пул) + ОДИН fit с early stopping ---
        progress = TimeProgressBar(
            label=f"Materialize+fit {EXPERIMENT}/{horizon_sec}s",
            start_ts_us=train_loader_ref.data_start_ts,
            end_ts_us=train_loader_ref.data_end_ts,
            chunk_sec=train_chunk_sec,
        )
        progress.start()
        try:
            disk_model, fit_info = fit_disk_model_multi(
                train_pairs=train_pairs,
                workdir=pool_dir,
                val_pairs=val_pairs,
                feature_names=feature_names,
                iterations=ITERATIONS,
                depth=DEPTH,
                learning_rate=LEARNING_RATE,
                border_count=BORDER_COUNT,
                od_wait=OD_WAIT,
                on_train_chunk=progress.update,
            )
        except Exception:
            print()
            raise
        else:
            progress.finish()

        print("Fit info:", fit_info)
        print("Trees after early stopping:", disk_model._model.tree_count_)

        # --- Eval для подбора alpha на УЖЕ обученной модели (по обоим инструментам) ---
        val_result = evaluate_multi(
            model=disk_model,
            data_root=data_root,
            chunk_sec=val_chunk_sec,
            valid_from_ts_sec=valid_from_ts_sec,
            valid_until_ts_sec=valid_until_ts_sec,
            horizon_sec=horizon_sec,
            tau_idx=tau_idx,
            experiment_name=EXPERIMENT,
            max_filter_fraction=MAX_FILTER_FRACTION,
            alpha_step=ALPHA_STEP,
        )
        all_results.append(val_result)

        # --- Сохранение модели и артефактов ---
        model_path = MODEL_DIR / f"{EXPERIMENT}_{horizon_sec}s.cbm"
        disk_model.save_model(model_path)

        # save_feature_importance ждёт pipeline с .model — соберём eval-пайплайн на любом loader.
        fi_inst = INSTRUMENTS[0]
        fi_datafiles = make_datafiles_for_instrument(data_root, fi_inst["name"])
        fi_loader = _build_loader(
            fi_datafiles, val_chunk_sec, valid_from_ts_sec, valid_until_ts_sec, fi_inst
        )
        fi_pipeline = _make_feature_pipeline(feature_specs, fi_loader, horizon_sec, fi_inst)
        fi_pipeline._model = disk_model
        feature_importance_path, feature_importance_plot_path = save_feature_importance(
            fi_pipeline, feature_specs, MODEL_DIR, EXPERIMENT, horizon_sec
        )

        val_results_path, metadata_path = _save_pipeline_artifacts(
            MODEL_DIR, EXPERIMENT, horizon_sec, feature_specs, val_result,
            model_path, feature_importance_path, feature_importance_plot_path,
            train_loader_ref.data_start_ts, train_loader_ref.data_end_ts,
            val_loader_ref.data_start_ts, val_loader_ref.data_end_ts,
            pool_dir=pool_dir,
            fit_info=fit_info,
        )

        print(f"\nSaved model to: {model_path}")
        print(f"Saved pool to: {pool_dir}")
        print(f"Saved validation results to: {val_results_path}")
        print(f"Saved feature importance to: {feature_importance_path}")
        print(f"Saved metadata to: {metadata_path}")

    if all_results:
        summary = (
            pl.concat(all_results)
            .filter(pl.col("kept_turnover_per_day") >= MIN_TURNOVER_PER_DAY)
            .sort(["horizon_sec", "score_bps"], descending=[False, True])
        )
        summary_path = MODEL_DIR / "summary.csv"
        summary.write_csv(summary_path)
        print(f"\nSaved summary to: {summary_path} ({summary.height} rows)")


if __name__ == "__main__":
    main()
