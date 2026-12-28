"""Fit and apply convex combinations of environmental and SSNI estimates."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


_CHECKPOINT = re.compile(r"outer_fold_(?P<fold>\d+)_seed_(?P<seed>-?\d+)")


def _finite_vector(values, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(result) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return result


def fit_two_expert_weight(observed, mdcf_prediction, ssni_prediction, *, l2: float = 0.0) -> float:
    """Estimate the environmental weight w by constrained least squares.

    Use paired out-of-fold predictions in concentration units. The SSNI
    weight is 1 - w. The solution is clipped to [0, 1] and falls back to
    equal weights when the denominator is negligible.
    """

    y = _finite_vector(observed, "observed")
    mdcf = _finite_vector(mdcf_prediction, "mdcf_prediction")
    ssni = _finite_vector(ssni_prediction, "ssni_prediction")
    if not (len(y) == len(mdcf) == len(ssni)):
        raise ValueError("Fusion vectors must have the same length")
    difference = mdcf - ssni
    denominator = float(np.dot(difference, difference) + max(float(l2), 0.0))
    if denominator <= 1e-15:
        return 0.5
    numerator = float(np.dot(difference, y - ssni))
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def apply_fusion(mdcf_prediction, ssni_prediction, weight_mdcf: float) -> np.ndarray:
    mdcf = _finite_vector(mdcf_prediction, "mdcf_prediction")
    ssni = _finite_vector(ssni_prediction, "ssni_prediction")
    if len(mdcf) != len(ssni):
        raise ValueError("Fusion vectors must have the same length")
    weight = float(weight_mdcf)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight_mdcf must be in [0, 1]")
    return np.maximum(weight * mdcf + (1.0 - weight) * ssni, 0.0)


def lock_final_weight(repeated_oof: pd.DataFrame, output_path: Path, *, l2: float = 0.0) -> dict[str, object]:
    """Fit a deployment weight from mean out-of-fold predictions per sample."""

    required = {"source_row", "observed_cd_mgkg", "mdcf_net", "ssni_log1p"}
    missing = required - set(repeated_oof.columns)
    if missing:
        raise KeyError(f"Repeated OOF table is missing {sorted(missing)}")
    grouped = repeated_oof.groupby("source_row", as_index=False).agg(
        observed_cd_mgkg=("observed_cd_mgkg", "first"),
        mdcf_net=("mdcf_net", "mean"),
        ssni_log1p=("ssni_log1p", "mean"),
    )
    weight = fit_two_expert_weight(
        grouped["observed_cd_mgkg"], grouped["mdcf_net"], grouped["ssni_log1p"], l2=l2
    )
    state = {
        "model_name": "MDCF-Net",
        "weight_mdcf_net": weight,
        "weight_ssni_log1p": 1.0 - weight,
        "constraint": "nonnegative weights summing to one",
        "fit_scope": "mean repeated OOF prediction per sample",
        "n_unique_samples": int(len(grouped)),
        "deployment_only": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def parse_fold_seed(path_or_name: str | Path) -> tuple[int, int]:
    match = _CHECKPOINT.search(Path(path_or_name).stem)
    if match is None:
        raise ValueError(f"Cannot recover outer fold and seed from {path_or_name}")
    return int(match.group("fold")), int(match.group("seed"))
