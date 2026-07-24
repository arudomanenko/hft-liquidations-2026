from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class CatBoostChunkRegressor:
    def __init__(self, **model_params: Any) -> None:
        from catboost import CatBoostRegressor

        self._model = CatBoostRegressor(**model_params)
        self._fitted = False

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "CatBoostChunkRegressor":
        fit_kwargs: Dict[str, Any] = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if self._fitted:
            fit_kwargs["init_model"] = self._model
        self._model.fit(X, y, **fit_kwargs)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return np.zeros(X.shape[0], dtype=np.float32)
        return np.asarray(self._model.predict(X), dtype=np.float32)


class CatBoostDiskRegressor:
    def __init__(self, **model_params: Any) -> None:
        from catboost import CatBoostRegressor

        self._model_params = dict(model_params)
        self._model = CatBoostRegressor(**self._model_params)
        self._fitted = False

    def fit_from_pool(
        self,
        pool_path: Path | str,
        column_description_path: Path | str,
        *,
        use_quantized: bool = True,
        delimiter: str | None = None,
    ) -> "CatBoostDiskRegressor":
        pool_path = Path(pool_path)
        column_description_path = Path(column_description_path)
        if delimiter is None:
            delimiter = "," if pool_path.suffix.lower() == ".csv" else "\t"

        if use_quantized:
            from catboost.utils import quantize

            quantized_path = pool_path.with_suffix(".quantized")
            pool = quantize(
                data_path=str(pool_path),
                column_description=str(column_description_path),
                delimiter=delimiter,
            )
            pool.save(str(quantized_path))
            train_pool = pool
        else:
            from catboost import Pool

            train_pool = Pool(
                str(pool_path),
                column_description=str(column_description_path),
                delimiter=delimiter,
            )

        self._model = self._model.__class__(**self._model_params)
        self._model.fit(train_pool)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return np.zeros(X.shape[0], dtype=np.float32)
        return np.asarray(self._model.predict(X), dtype=np.float32)


def build_model(model_type: str, task: str, model_params: Optional[Dict[str, Any]] = None) -> Any:
    if task.lower() != "regression":
        raise ValueError("Only 'regression' task is supported")

    params = dict(
        {
            "loss_function": "RMSE",
            "iterations": 2000,
            "depth": 6,
            "learning_rate": 0.03,
            "random_seed": 42,
            "allow_writing_files": False,
            "verbose": 200,
        }
        | dict(model_params or {})
    )

    model_type = model_type.lower()
    if model_type == "catboost_chunk":
        return CatBoostChunkRegressor(**params)
    if model_type == "catboost_disk":
        return CatBoostDiskRegressor(**params)
    raise ValueError("Supported model_type values: 'catboost_disk', 'catboost_chunk'")


def supports_partial_fit(model: Any) -> bool:
    return callable(getattr(model, "partial_fit", None))


def supports_disk_fit(model: Any) -> bool:
    return callable(getattr(model, "fit_from_pool", None))


def supports_warm_start_growth(model: Any) -> bool:
    return bool(getattr(model, "warm_start", False)) and callable(getattr(model, "fit", None))
