"""Deterministic strictly increasing calibration for Stage 05m.

The calibrator is fitted only on training predictions and targets. It first
aggregates exact duplicate scores, forms deterministic equal-count bins, and
fits a weighted isotonic regression after removing a frozen positive slope.
Adding the slope back guarantees a strictly positive slope between distinct
knots. Piecewise-linear interpolation therefore preserves every input rank and
does not create new ties between distinct floating-point scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Sequence

import numpy as np


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _weighted_pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted nondecreasing isotonic regression via pooled adjacent violators."""
    if values.ndim != 1 or weights.ndim != 1 or values.shape != weights.shape:
        raise ValueError("values and weights must be equal-length vectors")
    if values.size == 0:
        raise ValueError("PAVA requires at least one observation")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)):
        raise ValueError("PAVA inputs must be finite")
    if np.any(weights <= 0.0):
        raise ValueError("PAVA weights must be positive")

    block_value: list[float] = []
    block_weight: list[float] = []
    block_start: list[int] = []
    block_end: list[int] = []
    for index, (value, weight) in enumerate(zip(values.tolist(), weights.tolist(), strict=True)):
        block_value.append(float(value))
        block_weight.append(float(weight))
        block_start.append(index)
        block_end.append(index + 1)
        while len(block_value) >= 2 and block_value[-2] > block_value[-1]:
            merged_weight = block_weight[-2] + block_weight[-1]
            merged_value = (
                block_value[-2] * block_weight[-2] + block_value[-1] * block_weight[-1]
            ) / merged_weight
            block_value[-2:] = [merged_value]
            block_weight[-2:] = [merged_weight]
            block_start[-2:] = [block_start[-2]]
            block_end[-2:] = [block_end[-1]]

    fitted = np.empty_like(values, dtype=np.float64)
    for value, start, end in zip(block_value, block_start, block_end, strict=True):
        fitted[start:end] = value
    return fitted


def _aggregate_duplicates(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]
    unique_x: list[float] = []
    mean_y: list[float] = []
    counts: list[float] = []
    start = 0
    while start < x_sorted.size:
        end = start + 1
        while end < x_sorted.size and x_sorted[end] == x_sorted[start]:
            end += 1
        unique_x.append(float(x_sorted[start]))
        mean_y.append(float(np.mean(y_sorted[start:end], dtype=np.float64)))
        counts.append(float(end - start))
        start = end
    return (
        np.asarray(unique_x, dtype=np.float64),
        np.asarray(mean_y, dtype=np.float64),
        np.asarray(counts, dtype=np.float64),
    )


def _equal_count_bins(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    maximum_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if maximum_bins < 2:
        raise ValueError("maximum_bins must be at least 2")
    if x.size <= maximum_bins:
        return x.copy(), y.copy(), weights.copy()
    total = float(weights.sum())
    target = total / float(maximum_bins)
    bx: list[float] = []
    by: list[float] = []
    bw: list[float] = []
    accum_x = accum_y = accum_w = 0.0
    remaining_bins = maximum_bins
    for index, (xi, yi, wi) in enumerate(zip(x.tolist(), y.tolist(), weights.tolist(), strict=True)):
        accum_x += xi * wi
        accum_y += yi * wi
        accum_w += wi
        remaining_groups = x.size - index - 1
        should_close = accum_w >= target and remaining_groups >= remaining_bins - 1
        if should_close or index == x.size - 1:
            bx.append(accum_x / accum_w)
            by.append(accum_y / accum_w)
            bw.append(accum_w)
            accum_x = accum_y = accum_w = 0.0
            remaining_bins -= 1
            remaining_total = total - sum(bw)
            if remaining_bins > 0:
                target = remaining_total / float(remaining_bins)
    return (
        np.asarray(bx, dtype=np.float64),
        np.asarray(by, dtype=np.float64),
        np.asarray(bw, dtype=np.float64),
    )


@dataclass(frozen=True)
class StrictMonotonicCalibrator:
    knot_x: tuple[float, ...]
    knot_y: tuple[float, ...]
    minimum_slope: float
    maximum_bins: int
    training_prediction_sha256: str
    training_target_sha256: str

    def __post_init__(self) -> None:
        if len(self.knot_x) != len(self.knot_y) or len(self.knot_x) == 0:
            raise ValueError("calibrator knots must be nonempty and aligned")
        x = np.asarray(self.knot_x, dtype=np.float64)
        y = np.asarray(self.knot_y, dtype=np.float64)
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("calibrator knots must be finite")
        if x.size > 1 and not np.all(np.diff(x) > 0.0):
            raise ValueError("knot_x must be strictly increasing")
        if y.size > 1 and not np.all(np.diff(y) > 0.0):
            raise ValueError("knot_y must be strictly increasing")
        if not math.isfinite(self.minimum_slope) or self.minimum_slope <= 0.0:
            raise ValueError("minimum_slope must be finite and positive")

    @property
    def schema_version(self) -> str:
        return "1.0.0"

    def transform(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("calibration inputs must be finite")
        knots_x = np.asarray(self.knot_x, dtype=np.float64)
        knots_y = np.asarray(self.knot_y, dtype=np.float64)
        if knots_x.size == 1:
            return knots_y[0] + self.minimum_slope * (x - knots_x[0])
        result = np.interp(x, knots_x, knots_y)
        left = x < knots_x[0]
        right = x > knots_x[-1]
        left_slope = max(
            self.minimum_slope,
            float((knots_y[1] - knots_y[0]) / (knots_x[1] - knots_x[0])),
        )
        right_slope = max(
            self.minimum_slope,
            float((knots_y[-1] - knots_y[-2]) / (knots_x[-1] - knots_x[-2])),
        )
        result[left] = knots_y[0] + left_slope * (x[left] - knots_x[0])
        result[right] = knots_y[-1] + right_slope * (x[right] - knots_x[-1])
        return result

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": self.schema_version,
            "method": "equal_count_binned_slope_constrained_isotonic_piecewise_linear",
            "knot_x": list(self.knot_x),
            "knot_y": list(self.knot_y),
            "minimum_slope": self.minimum_slope,
            "maximum_bins": self.maximum_bins,
            "training_prediction_sha256": self.training_prediction_sha256,
            "training_target_sha256": self.training_target_sha256,
        }
        body["calibrator_sha256"] = sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        return body

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StrictMonotonicCalibrator":
        return cls(
            knot_x=tuple(float(v) for v in value["knot_x"]),
            knot_y=tuple(float(v) for v in value["knot_y"]),
            minimum_slope=float(value["minimum_slope"]),
            maximum_bins=int(value["maximum_bins"]),
            training_prediction_sha256=str(value["training_prediction_sha256"]),
            training_target_sha256=str(value["training_target_sha256"]),
        )


def fit_strict_monotonic_calibrator(
    predictions: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    maximum_bins: int = 256,
    minimum_slope_ratio: float = 1.0e-6,
) -> StrictMonotonicCalibrator:
    x = np.asarray(predictions, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("predictions and targets must be aligned with at least two rows")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("training calibration data must be finite")
    if minimum_slope_ratio <= 0.0 or not math.isfinite(minimum_slope_ratio):
        raise ValueError("minimum_slope_ratio must be finite and positive")

    unique_x, mean_y, counts = _aggregate_duplicates(x, y)
    bin_x, bin_y, bin_weight = _equal_count_bins(unique_x, mean_y, counts, maximum_bins)
    prediction_scale = max(float(np.std(x, dtype=np.float64)), 1.0e-12)
    target_scale = max(float(np.std(y, dtype=np.float64)), 1.0e-12)
    minimum_slope = float(minimum_slope_ratio * target_scale / prediction_scale)
    adjusted = bin_y - minimum_slope * bin_x
    fitted_adjusted = _weighted_pava(adjusted, bin_weight)
    fitted_y = fitted_adjusted + minimum_slope * bin_x
    for index in range(1, fitted_y.size):
        required = fitted_y[index - 1] + minimum_slope * (bin_x[index] - bin_x[index - 1])
        if fitted_y[index] < required:
            fitted_y[index] = required
        if not fitted_y[index] > fitted_y[index - 1]:
            fitted_y[index] = np.nextafter(fitted_y[index - 1], math.inf)

    return StrictMonotonicCalibrator(
        knot_x=tuple(float(v) for v in bin_x.tolist()),
        knot_y=tuple(float(v) for v in fitted_y.tolist()),
        minimum_slope=minimum_slope,
        maximum_bins=int(maximum_bins),
        training_prediction_sha256=_array_sha256(x),
        training_target_sha256=_array_sha256(y),
    )


def rank_preservation_audit(raw: Sequence[float] | np.ndarray, calibrated: Sequence[float] | np.ndarray) -> dict[str, Any]:
    x = np.asarray(raw, dtype=np.float64).reshape(-1)
    y = np.asarray(calibrated, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("rank audit vectors must align")
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]
    raw_delta = np.diff(xs)
    calibrated_delta = np.diff(ys)
    distinct = raw_delta > 0.0
    tied = raw_delta == 0.0
    distinct_preserved = bool(np.all(calibrated_delta[distinct] > 0.0))
    ties_preserved = bool(np.all(calibrated_delta[tied] == 0.0))
    return {
        "pass": distinct_preserved and ties_preserved,
        "observation_count": int(x.size),
        "distinct_transition_count": int(np.sum(distinct)),
        "tie_transition_count": int(np.sum(tied)),
        "distinct_order_preserved": distinct_preserved,
        "existing_ties_preserved": ties_preserved,
        "new_ties_between_distinct_scores": int(np.sum(calibrated_delta[distinct] == 0.0)),
        "rank_reversals": int(np.sum(calibrated_delta[distinct] < 0.0)),
        "minimum_calibrated_distinct_delta": float(np.min(calibrated_delta[distinct])) if np.any(distinct) else None,
    }
