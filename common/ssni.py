"""Soil spatial-neighbor information (SSNI) for concentration prediction.

MDCF-Net uses the distance-weighted mean of log1p concentrations to
generate a separate spatial estimate. The main pipeline converts it
back to concentration units before fusion with the environmental model.
The feature and patch helpers support additional uses of SSNI. Supply
only training donors when computing estimates for held-out locations.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold


VALID_TRANSFORMS = frozenset({"raw", "log1p"})
SSNI_CONTEXT_NAMES = (
    "SSNI_Cd5_raw",
    "SSNI_Cd5_log1p",
    "SSNI_nearest_distance_m",
    "SSNI_neighbor_dispersion",
    "SSNI_neighbor_max",
    "SSNI_effective_neighbors",
)


def ssni_enabled(candidate: dict[str, object] | None) -> bool:
    if candidate is None:
        return False
    return str(candidate.get("ssni_mode", "none")).strip().lower() in VALID_TRANSFORMS


def _validate_inputs(
    query_xy: np.ndarray, donor_xy: np.ndarray, donor_cd: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query = np.asarray(query_xy, dtype=np.float64)
    donors = np.asarray(donor_xy, dtype=np.float64)
    values = np.asarray(donor_cd, dtype=np.float64).reshape(-1)
    if query.ndim != 2 or query.shape[1] != 2:
        raise ValueError("query_xy must have shape (n, 2)")
    if donors.ndim != 2 or donors.shape[1] != 2 or len(donors) != len(values):
        raise ValueError("donor_xy and donor_cd must have matching rows")
    if not len(donors):
        raise ValueError("SSNI requires at least one donor")
    if not np.all(np.isfinite(query)) or not np.all(np.isfinite(donors)):
        raise ValueError("SSNI coordinates must be finite")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("SSNI donor concentrations must be finite and nonnegative")
    return query, donors, values


def ssni_values(
    query_xy: np.ndarray,
    donor_xy: np.ndarray,
    donor_cd: np.ndarray,
    *,
    k: int,
    power: float = 2.0,
    transform: str = "raw",
    minimum_distance: float = 1.0,
    exclude_donor_positions: np.ndarray | None = None,
    donor_tree: cKDTree | None = None,
) -> np.ndarray:
    """Return a distance-weighted mean for each query.

    The raw transform averages concentrations in their original units.
    The log1p transform averages log1p values. Use ssni_to_cd to convert
    a log-scale estimate back to concentration units.
    """

    query, donors, values = _validate_inputs(query_xy, donor_xy, donor_cd)
    mode = str(transform).strip().lower()
    if mode not in VALID_TRANSFORMS:
        raise ValueError(f"Unknown SSNI transform: {transform!r}")
    k = int(k)
    if k < 1:
        raise ValueError("SSNI k must be at least 1")
    power = float(power)
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError("SSNI power must be positive")
    floor = float(minimum_distance)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("minimum_distance must be non-negative")

    excluded: np.ndarray | None = None
    if exclude_donor_positions is not None:
        excluded = np.asarray(exclude_donor_positions, dtype=np.int64).reshape(-1)
        if len(excluded) != len(query):
            raise ValueError("exclude_donor_positions must match query rows")
        if np.any(excluded >= len(donors)):
            raise ValueError("An excluded donor position is outside donor_xy")
    needs_exclusion = excluded is not None and bool(np.any(excluded >= 0))
    if needs_exclusion and len(donors) <= k:
        raise ValueError("Leave-one-out SSNI requires more donors than k")
    query_k = min(len(donors), k + (1 if needs_exclusion else 0))
    tree = donor_tree if donor_tree is not None else cKDTree(donors)
    if int(tree.n) != len(donors):
        raise ValueError("donor_tree size differs from donor_xy")
    workers = max(1, int(os.environ.get("SOIL_CPU_THREADS", "1")))
    distances, positions = tree.query(query, k=query_k, workers=workers)
    if query_k == 1:
        distances = distances.reshape(-1, 1)
        positions = positions.reshape(-1, 1)

    selected_distances = np.empty((len(query), min(k, len(donors))), dtype=np.float64)
    selected_positions = np.empty_like(selected_distances, dtype=np.int64)
    for row in range(len(query)):
        keep = np.ones(query_k, dtype=bool)
        if excluded is not None and excluded[row] >= 0:
            keep &= positions[row] != excluded[row]
        kept_distance = distances[row][keep]
        kept_position = positions[row][keep]
        if len(kept_position) < k:
            raise RuntimeError("Could not retain k donors after SSNI self exclusion")
        selected_distances[row] = kept_distance[:k]
        selected_positions[row] = kept_position[:k]

    neighbor_values = values[selected_positions]
    transformed = np.log1p(neighbor_values) if mode == "log1p" else neighbor_values
    distance_floor = max(floor, np.finfo(np.float64).eps)
    weights = 1.0 / np.maximum(selected_distances, distance_floor) ** power
    result = np.sum(weights * transformed, axis=1) / np.sum(weights, axis=1)
    if not np.all(np.isfinite(result)):
        raise RuntimeError("SSNI calculation produced non-finite values")
    return result


def ssni_to_cd(values: np.ndarray, transform: str) -> np.ndarray:
    mode = str(transform).strip().lower()
    array = np.asarray(values, dtype=np.float64)
    if mode == "raw":
        return np.maximum(array, 0.0)
    if mode == "log1p":
        return np.maximum(np.expm1(array), 0.0)
    raise ValueError(f"Unknown SSNI transform: {transform!r}")


def ssni_context(
    query_xy: np.ndarray,
    donor_xy: np.ndarray,
    donor_cd: np.ndarray,
    *,
    k: int = 5,
    power: float = 2.0,
    minimum_distance: float = 1.0,
    exclude_donor_positions: np.ndarray | None = None,
    donor_tree: cKDTree | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return six statistics for the same set of nearest neighbors.

    Columns contain the weighted raw mean, weighted log1p mean, nearest
    distance, weighted standard deviation, maximum concentration and
    effective neighbor count, in that order.
    """

    query, donors, values = _validate_inputs(query_xy, donor_xy, donor_cd)
    k = int(k)
    power = float(power)
    floor = float(minimum_distance)
    if k < 1 or power <= 0.0 or floor < 0.0:
        raise ValueError("SSNI k/power/minimum_distance are invalid")
    excluded = None
    if exclude_donor_positions is not None:
        excluded = np.asarray(exclude_donor_positions, dtype=np.int64).reshape(-1)
        if len(excluded) != len(query):
            raise ValueError("exclude_donor_positions must match query rows")
        if np.any(excluded >= len(donors)):
            raise ValueError("An excluded donor position is outside donor_xy")
    needs_exclusion = excluded is not None and bool(np.any(excluded >= 0))
    if needs_exclusion and len(donors) <= k:
        raise ValueError("Leave-one-out SSNI requires more donors than k")
    if len(donors) < k:
        raise ValueError("SSNI requires at least k donors")

    query_k = k + (1 if needs_exclusion else 0)
    tree = donor_tree if donor_tree is not None else cKDTree(donors)
    workers = max(1, int(os.environ.get("SOIL_CPU_THREADS", "1")))
    distances, positions = tree.query(query, k=query_k, workers=workers)
    if query_k == 1:
        distances = distances.reshape(-1, 1)
        positions = positions.reshape(-1, 1)
    selected_distance = np.empty((len(query), k), dtype=np.float64)
    selected_position = np.empty((len(query), k), dtype=np.int64)
    for row in range(len(query)):
        keep = np.ones(query_k, dtype=bool)
        if excluded is not None and excluded[row] >= 0:
            keep &= positions[row] != excluded[row]
        if int(np.sum(keep)) < k:
            raise RuntimeError("Could not retain k donors after SSNI self exclusion")
        selected_distance[row] = distances[row][keep][:k]
        selected_position[row] = positions[row][keep][:k]

    neighbor_cd = values[selected_position]
    distance_floor = max(floor, np.finfo(np.float64).eps)
    raw_weight = 1.0 / np.maximum(selected_distance, distance_floor) ** power
    weight = raw_weight / np.sum(raw_weight, axis=1, keepdims=True)
    raw_mean = np.sum(weight * neighbor_cd, axis=1)
    log_mean = np.sum(weight * np.log1p(neighbor_cd), axis=1)
    dispersion = np.sqrt(
        np.sum(weight * np.square(neighbor_cd - raw_mean[:, None]), axis=1)
    )
    effective = 1.0 / np.sum(np.square(weight), axis=1)
    context = np.column_stack(
        (
            raw_mean,
            log_mean,
            selected_distance[:, 0],
            dispersion,
            np.max(neighbor_cd, axis=1),
            effective,
        )
    )
    if not np.all(np.isfinite(context)):
        raise RuntimeError("SSNI context produced non-finite values")
    return context, SSNI_CONTEXT_NAMES


def build_fold_ssni_context(
    xy: np.ndarray,
    cd_mgkg: np.ndarray,
    train_idx: np.ndarray,
    *,
    k: int = 5,
    power: float = 2.0,
    minimum_distance: float = 1.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build SSNI context using only the supplied training donors."""

    coords = np.asarray(xy, dtype=np.float64)
    target = np.asarray(cd_mgkg, dtype=np.float64).reshape(-1)
    training = np.asarray(train_idx, dtype=np.int64).reshape(-1)
    if len(coords) != len(target):
        raise ValueError("Coordinate and target lengths differ")
    if len(np.unique(training)) != len(training):
        raise ValueError("train_idx contains duplicates")
    donors = coords[training]
    donor_cd = target[training]
    tree = cKDTree(donors)
    result = np.empty((len(coords), len(SSNI_CONTEXT_NAMES)), dtype=np.float64)
    result[training], _ = ssni_context(
        donors,
        donors,
        donor_cd,
        k=k,
        power=power,
        minimum_distance=minimum_distance,
        exclude_donor_positions=np.arange(len(training), dtype=np.int64),
        donor_tree=tree,
    )
    other_mask = np.ones(len(coords), dtype=bool)
    other_mask[training] = False
    other = np.flatnonzero(other_mask)
    if len(other):
        result[other], _ = ssni_context(
            coords[other],
            donors,
            donor_cd,
            k=k,
            power=power,
            minimum_distance=minimum_distance,
            donor_tree=tree,
        )
    return result, {
        "feature_names": list(SSNI_CONTEXT_NAMES),
        "k": int(k),
        "power": float(power),
        "fit_scope": "current_training_fold_only",
        "training_rows": "leave_one_out",
    }


def build_fold_ssni_context_patches(
    xy: np.ndarray,
    cd_mgkg: np.ndarray,
    train_idx: np.ndarray,
    *,
    k: int = 5,
    patch_size: int = 7,
    pixel_size_m: float = 30.0,
    power: float = 2.0,
    minimum_distance: float = 1.0,
) -> np.ndarray:
    """Compute six SSNI channels for each query patch using training donors."""

    coords = np.asarray(xy, dtype=np.float64)
    target = np.asarray(cd_mgkg, dtype=np.float64).reshape(-1)
    training = np.asarray(train_idx, dtype=np.int64).reshape(-1)
    size = int(patch_size)
    pixel = float(pixel_size_m)
    if size < 1 or size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer")
    if pixel <= 0.0:
        raise ValueError("pixel_size_m must be positive")
    radius = size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * pixel
    dx, dy = np.meshgrid(offsets, offsets)
    grid_offsets = np.column_stack((dx.reshape(-1), dy.reshape(-1)))
    queries = (coords[:, None, :] + grid_offsets[None, :, :]).reshape(-1, 2)
    donors = coords[training]
    donor_cd = target[training]
    donor_position = np.full(len(coords), -1, dtype=np.int64)
    donor_position[training] = np.arange(len(training), dtype=np.int64)
    excluded = np.repeat(donor_position, size * size)
    values, _ = ssni_context(
        queries,
        donors,
        donor_cd,
        k=k,
        power=power,
        minimum_distance=minimum_distance,
        exclude_donor_positions=excluded,
        donor_tree=cKDTree(donors),
    )
    patches = values.reshape(len(coords), size, size, len(SSNI_CONTEXT_NAMES))
    return np.moveaxis(patches, -1, 1).astype(np.float32)


def build_fold_ssni_features(
    xy: np.ndarray,
    cd_mgkg: np.ndarray,
    train_idx: np.ndarray,
    *,
    k: int,
    power: float = 2.0,
    transform: str = "raw",
    minimum_distance: float = 1.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Compute a fold-specific SSNI feature, excluding each training query itself."""

    coords = np.asarray(xy, dtype=np.float64)
    target = np.asarray(cd_mgkg, dtype=np.float64).reshape(-1)
    training = np.asarray(train_idx, dtype=np.int64).reshape(-1)
    if len(coords) != len(target):
        raise ValueError("Coordinate and target lengths differ")
    if len(np.unique(training)) != len(training):
        raise ValueError("train_idx contains duplicates")
    donor_xy = coords[training]
    donor_cd = target[training]
    tree = cKDTree(donor_xy)
    output = np.empty(len(coords), dtype=np.float64)
    output[training] = ssni_values(
        donor_xy,
        donor_xy,
        donor_cd,
        k=k,
        power=power,
        transform=transform,
        minimum_distance=minimum_distance,
        exclude_donor_positions=np.arange(len(training), dtype=np.int64),
        donor_tree=tree,
    )
    other_mask = np.ones(len(coords), dtype=bool)
    other_mask[training] = False
    other = np.flatnonzero(other_mask)
    if len(other):
        output[other] = ssni_values(
            coords[other],
            donor_xy,
            donor_cd,
            k=k,
            power=power,
            transform=transform,
            minimum_distance=minimum_distance,
            donor_tree=tree,
        )
    return output.reshape(-1, 1), {
        "feature_name": f"SSNI_Cd_{str(transform).strip().lower()}",
        "transform": str(transform).strip().lower(),
        "k": int(k),
        "power": float(power),
        "fit_scope": "training_leave_one_out__other_training_donors_only",
    }


def build_fold_ssni_patches(
    xy: np.ndarray,
    cd_mgkg: np.ndarray,
    train_idx: np.ndarray,
    *,
    k: int,
    patch_size: int,
    pixel_size_m: float,
    power: float = 2.0,
    transform: str = "raw",
    minimum_distance: float = 1.0,
) -> np.ndarray:
    """Compute SSNI patches per query using only the supplied training donors."""

    coords = np.asarray(xy, dtype=np.float64)
    target = np.asarray(cd_mgkg, dtype=np.float64).reshape(-1)
    training = np.asarray(train_idx, dtype=np.int64).reshape(-1)
    size = int(patch_size)
    if size < 1 or size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer")
    pixel = float(pixel_size_m)
    if not np.isfinite(pixel) or pixel <= 0.0:
        raise ValueError("pixel_size_m must be positive")
    radius = size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * pixel
    dx, dy = np.meshgrid(offsets, offsets)
    grid_offsets = np.column_stack((dx.reshape(-1), dy.reshape(-1)))
    queries = (coords[:, None, :] + grid_offsets[None, :, :]).reshape(-1, 2)

    donor_xy = coords[training]
    donor_cd = target[training]
    donor_position_by_row = np.full(len(coords), -1, dtype=np.int64)
    donor_position_by_row[training] = np.arange(len(training), dtype=np.int64)
    excluded = np.repeat(donor_position_by_row, size * size)
    values = ssni_values(
        queries,
        donor_xy,
        donor_cd,
        k=k,
        power=power,
        transform=transform,
        minimum_distance=minimum_distance,
        exclude_donor_positions=excluded,
        donor_tree=cKDTree(donor_xy),
    )
    patches = values.reshape(len(coords), 1, size, size)
    if not np.all(np.isfinite(patches)):
        raise RuntimeError("SSNI patch construction produced non-finite values")
    return patches


def select_ssni_k(
    xy: np.ndarray,
    cd_mgkg: np.ndarray,
    *,
    candidate_ks: Iterable[int] = range(1, 11),
    n_splits: int = 10,
    seed: int = 42,
    power: float = 2.0,
    transform: str = "raw",
    minimum_distance: float = 1.0,
) -> tuple[int, pd.DataFrame]:
    """Select the neighbor count by cross-validated RMSE on the calibration rows."""

    coords = np.asarray(xy, dtype=np.float64)
    target = np.asarray(cd_mgkg, dtype=np.float64).reshape(-1)
    if len(coords) != len(target):
        raise ValueError("Coordinate and target lengths differ")
    split_count = min(int(n_splits), len(target))
    if split_count < 2:
        raise ValueError("SSNI k selection requires at least two folds")
    ks = sorted({int(value) for value in candidate_ks})
    if not ks or ks[0] < 1:
        raise ValueError("candidate_ks must contain positive integers")
    smallest_train = len(target) - int(np.ceil(len(target) / split_count))
    if ks[-1] > smallest_train:
        raise ValueError("An SSNI k exceeds the smallest calibration fold")

    predictions = {k: np.full(len(target), np.nan, dtype=np.float64) for k in ks}
    splitter = KFold(n_splits=split_count, shuffle=True, random_state=int(seed))
    for train_local, valid_local in splitter.split(coords):
        tree = cKDTree(coords[train_local])
        for k in ks:
            feature = ssni_values(
                coords[valid_local],
                coords[train_local],
                target[train_local],
                k=k,
                power=power,
                transform=transform,
                minimum_distance=minimum_distance,
                donor_tree=tree,
            )
            predictions[k][valid_local] = ssni_to_cd(feature, transform)
    rows = []
    for k in ks:
        residual = predictions[k] - target
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        rows.append({"k": k, "rmse": rmse})
    diagnostics = pd.DataFrame(rows).sort_values(["rmse", "k"]).reset_index(drop=True)
    return int(diagnostics.loc[0, "k"]), diagnostics
