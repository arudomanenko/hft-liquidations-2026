from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import polars as pl

from liquidation_task_tools.base import Feature
from liquidation_task_tools.validation import ValidationErrorReason, validate

Chunk = Mapping[str, pl.DataFrame]
TargetBuilder = Callable[[Chunk], np.ndarray]
SampleWeightBuilder = Callable[[Chunk], np.ndarray]


@dataclass(frozen=True)
class FeatureSpec:
    feature: Feature
    source_map: dict[str, str]
    params: dict[str, Any] = field(default_factory=dict)


class RegressionPipeline:
    """The single feature/target path shared by materialization and inference."""

    def __init__(
        self,
        model: Any,
        feature_specs: Sequence[FeatureSpec],
        sample_weight_builder: SampleWeightBuilder | None,
        target_builder: TargetBuilder | None,
    ) -> None:
        self._model = model
        self._feature_specs = list(feature_specs)
        self._sample_weight_builder = sample_weight_builder
        self._target_builder = target_builder

    @staticmethod
    def _feature_kwargs(spec: FeatureSpec, chunk: Chunk) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        for argument, chunk_key in spec.source_map.items():
            if chunk_key not in chunk:
                raise KeyError(
                    f"missing chunk key '{chunk_key}' for feature "
                    f"'{spec.feature.name}'"
                )
            kwargs[argument] = chunk[chunk_key]
        kwargs.update(spec.params)
        return kwargs

    def compute_feature_matrix(self, chunk: Chunk) -> np.ndarray:
        columns: list[np.ndarray] = []
        expected_rows: int | None = None
        for spec in self._feature_specs:
            kwargs = self._feature_kwargs(spec, chunk)
            values, feature_ts, max_used_ts = spec.feature.calculate(**kwargs)
            values = np.asarray(values)
            feature_ts = np.asarray(feature_ts)
            max_used_ts = np.asarray(max_used_ts)
            trades_ts = kwargs["trades"]["timestamp"].to_numpy()

            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2 or values.shape[1] != 1:
                raise ValueError(
                    f"feature '{spec.feature.name}' must return shape (n, 1), "
                    f"got {values.shape}"
                )
            if expected_rows is None:
                expected_rows = values.shape[0]
            elif values.shape[0] != expected_rows:
                raise ValueError("all features must return the same row count")

            validation_result = validate(
                features=values,
                trades_ts=trades_ts,
                max_used_ts=max_used_ts,
                features_ts=feature_ts,
            )
            if validation_result is not ValidationErrorReason.OK:
                raise ValueError(
                    f"feature '{spec.feature.name}' failed validation: "
                    f"{validation_result.name}"
                )
            columns.append(values.astype(np.float32, copy=False))

        if not columns:
            raise ValueError("at least one feature is required")
        return np.hstack(columns)

    def build_training_batch(
        self,
        chunk: Chunk,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._target_builder is None or self._sample_weight_builder is None:
            raise ValueError("target and sample-weight builders are required")
        X = self.compute_feature_matrix(chunk)
        y = np.asarray(self._target_builder(chunk), dtype=np.float32).reshape(-1)
        weights = np.asarray(
            self._sample_weight_builder(chunk), dtype=np.float32
        ).reshape(-1)
        if X.shape[0] != y.size or y.size != weights.size:
            raise ValueError("features, target, and weights must have equal row counts")
        keep = np.isfinite(y) & np.isfinite(weights) & (weights > 0)
        return X[keep], y[keep], weights[keep]

    def predict_chunk(self, chunk: Chunk) -> np.ndarray:
        return np.asarray(
            self._model.predict(self.compute_feature_matrix(chunk)),
            dtype=np.float32,
        ).reshape(-1)
