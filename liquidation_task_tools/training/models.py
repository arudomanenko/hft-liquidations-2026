from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class CatBoostDiskRegressor:
    def __init__(self, **model_params: Any) -> None:
        from catboost import CatBoostRegressor

        self.model_params = dict(model_params)
        self._model = CatBoostRegressor(**self.model_params)
        self._fitted = False

    def fit_from_pool(
        self,
        pool_path: Path | str,
        column_description_path: Path | str,
        *,
        reuse_quantized: bool = True,
    ) -> "CatBoostDiskRegressor":
        from catboost import Pool
        from catboost.utils import quantize

        pool_path = Path(pool_path)
        cd_path = Path(column_description_path)
        quantized_path = pool_path.with_suffix(".quantized")
        if reuse_quantized and quantized_path.is_file():
            train_pool = Pool(f"quantized://{quantized_path}")
        else:
            train_pool = quantize(
                data_path=str(pool_path),
                column_description=str(cd_path),
                delimiter=",",
                border_count=int(self.model_params.get("border_count", 64)),
            )
            train_pool.save(str(quantized_path))

        self._model = self._model.__class__(**self.model_params)
        self._model.fit(train_pool)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        return np.asarray(self._model.predict(X), dtype=np.float32)

    def feature_importance(self) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        return np.asarray(
            self._model.get_feature_importance(type="FeatureImportance"),
            dtype=np.float64,
        )

    def save_model(self, path: Path | str) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        self._model.save_model(str(path))

    @classmethod
    def load(cls, path: Path | str) -> "CatBoostDiskRegressor":
        from catboost import CatBoostRegressor

        result = cls(allow_writing_files=False, verbose=False)
        result._model = CatBoostRegressor()
        result._model.load_model(str(path))
        result._fitted = True
        return result
