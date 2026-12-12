"""Dataset and metric helpers for training."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd


@dataclass
class DataValidationResult:
    total_rows: int = 0
    total_groups: int = 0
    valid_groups: int = 0
    skipped_single_candidate: int = 0
    skipped_no_target: int = 0
    skipped_all_nan: int = 0

    candidate_counts: List[int] = field(default_factory=list)

    groups_with_ties: int = 0
    total_positives: int = 0

    delta_e_ranges: List[float] = field(default_factory=list)

    def print_summary(self):
        print("\n" + "=" * 60)
        print("data summary")
        print("=" * 60)

        print(f"\n[rows and states]")
        print(f"  rows: {self.total_rows:,}")
        print(f"  states: {self.total_groups:,}")
        print(f"  usable states: {self.valid_groups:,} ({100*self.valid_groups/max(self.total_groups,1):.1f}%)")

        print(f"\n[states left out]")
        print(f"  one candidate: {self.skipped_single_candidate:,} ({100*self.skipped_single_candidate/max(self.total_groups,1):.1f}%)")
        print(f"  no positive label: {self.skipped_no_target:,} ({100*self.skipped_no_target/max(self.total_groups,1):.1f}%)")
        print(f"  no label: {self.skipped_all_nan:,} ({100*self.skipped_all_nan/max(self.total_groups,1):.1f}%)")

        if self.candidate_counts:
            counts = np.array(self.candidate_counts)
            print(f"\n[candidates per state]")
            print(f"  min: {counts.min()}")
            print(f"  median: {np.median(counts):.1f}")
            print(f"  mean: {counts.mean():.1f}")
            print(f"  p90: {np.percentile(counts, 90):.1f}")
            print(f"  max: {counts.max()}")

        if self.total_groups > 0:
            print(f"\n[ties]")
            print(f"  states with a tie of the best label: {self.groups_with_ties:,} ({100*self.groups_with_ties/max(self.valid_groups,1):.1f}%)")

        if self.delta_e_ranges:
            ranges = np.array(self.delta_e_ranges)
            print(f"\n[label range within a state]")
            print(f"  min: {ranges.min():.4f}")
            print(f"  median: {np.median(ranges):.4f}")
            print(f"  mean: {ranges.mean():.4f}")
            print(f"  max: {ranges.max():.4f}")

            small_range = (ranges < 1e-6).sum()
            if small_range > 0:
                print(f"  states with a range below 1e-6: {small_range} ({100*small_range/len(ranges):.1f}%)")

        print("=" * 60)


def validate_candidate_data(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str = "delta_E",
    candidate_id_col: Optional[str] = None,
    verbose: bool = True,
) -> DataValidationResult:
    result = DataValidationResult()
    result.total_rows = len(df)

    for col in group_cols:
        if col not in df.columns:
            raise ValueError(f"group column '{col}' is not in the data")

    if candidate_id_col is None:
        for col in ["candidate_id", "cube_id", "A_cube_id"]:
            if col in df.columns:
                candidate_id_col = col
                break

    if candidate_id_col is None:
        warnings.warn(
            "no candidate id column (candidate_id/cube_id/A_cube_id). "
            "The data may hold the executed actions only."
        )

    if target_col not in df.columns:
        raise ValueError(f"label column '{target_col}' is not in the data")

    grouped = df.groupby(group_cols, sort=False)
    result.total_groups = len(grouped)

    for group_key, group_df in grouped:
        n_candidates = len(group_df)

        if n_candidates < 2:
            result.skipped_single_candidate += 1
            continue

        target_values = group_df[target_col].values

        if np.all(np.isnan(target_values)):
            result.skipped_all_nan += 1
            continue

        result.valid_groups += 1
        result.candidate_counts.append(n_candidates)

        valid_targets = target_values[~np.isnan(target_values)]
        if len(valid_targets) > 1:
            range_val = valid_targets.max() - valid_targets.min()
            result.delta_e_ranges.append(range_val)

        max_val = valid_targets.max()
        n_max = (valid_targets == max_val).sum()
        if n_max > 1:
            result.groups_with_ties += 1
        result.total_positives += n_max

    if result.valid_groups == 0:
        if result.skipped_single_candidate == result.total_groups:
            raise ValueError(
                f"The data cannot be used for ranking. "
                f"All {result.total_groups} states have a single candidate. "
                f""
                f"Every state needs all its candidates."
            )
        else:
            raise ValueError(
                f"No state can be used for training: "
                f"{result.skipped_single_candidate} with one candidate, "
                f"{result.skipped_all_nan} without labels."
            )

    if verbose:
        result.print_summary()

    return result


def generate_optimal_labels(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str = "delta_E",
    tie_break: str = "first",
    eps: float = 1e-6,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if verbose:
        print("\n" + "=" * 60)
        print(f"best candidate of every state (is_optimal), tie_break={tie_break}")
        print("=" * 60)

    df = df.copy()

    if target_col not in df.columns:
        raise ValueError(f"label column '{target_col}' is missing")

    df["is_optimal"] = 0
    df["is_optimal_any"] = 0

    label_info = {
        "tie_break": tie_break,
        "eps": eps,
        "n_groups": 0,
        "n_positives_first": 0,
        "n_positives_any": 0,
        "n_ties": 0,
    }

    is_optimal_list = []
    is_optimal_any_list = []

    for group_key, group_indices in df.groupby(group_cols, sort=False).groups.items():
        group_df = df.loc[group_indices]
        target_values = group_df[target_col].values

        is_optimal = np.zeros(len(group_df), dtype=int)
        is_optimal_any = np.zeros(len(group_df), dtype=int)

        valid_mask = ~np.isnan(target_values)
        if not valid_mask.any():
            is_optimal_list.extend(is_optimal.tolist())
            is_optimal_any_list.extend(is_optimal_any.tolist())
            continue

        label_info["n_groups"] += 1

        valid_values = target_values[valid_mask]
        max_val = valid_values.max()

        is_max_any = valid_mask & (target_values >= max_val - eps)
        is_optimal_any = is_max_any.astype(int)
        label_info["n_positives_any"] += is_max_any.sum()

        n_max = is_max_any.sum()
        if n_max > 1:
            label_info["n_ties"] += 1

        if tie_break == "first":
            is_optimal = np.zeros_like(target_values, dtype=int)
            first_max_idx = np.where(is_max_any)[0][0]
            is_optimal[first_max_idx] = 1
            label_info["n_positives_first"] += 1
        else:
            is_optimal = is_max_any.astype(int)
            label_info["n_positives_first"] += is_max_any.sum()

        is_optimal_list.extend(is_optimal.tolist())
        is_optimal_any_list.extend(is_optimal_any.tolist())

    df["is_optimal"] = is_optimal_list
    df["is_optimal_any"] = is_optimal_any_list

    if verbose:
        print(f"\n[labels]")
        print(f"  states: {label_info['n_groups']}")
        print(f"  is_optimal=1: {(df['is_optimal'] == 1).sum()}")
        if tie_break == "first":
            print(f"  is_optimal_any=1: {label_info['n_positives_any']}")
        print(f"  states with a tie of the best label: {label_info['n_ties']} ({100*label_info['n_ties']/max(label_info['n_groups'],1):.1f}%)")

        optimal_values = df[df["is_optimal"] == 1][target_col]
        all_values = df[target_col].dropna()
        print(f"\n[{target_col}]")
        print(f"  all candidates: mean={all_values.mean():.4f}, std={all_values.std():.4f}")
        print(f"  best candidates: mean={optimal_values.mean():.4f}, std={optimal_values.std():.4f}")

    return df, label_info


@dataclass
class FeatureScaler:
    feature_cols: List[str]
    mean: np.ndarray
    std: np.ndarray
    eps: float = 1e-8

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for i, col in enumerate(self.feature_cols):
            if col in df.columns:
                df[col] = (df[col] - self.mean[i]) / (self.std[i] + self.eps)
        return df

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_cols": self.feature_cols,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FeatureScaler":
        return cls(
            feature_cols=d["feature_cols"],
            mean=np.array(d["mean"]),
            std=np.array(d["std"]),
            eps=d.get("eps", 1e-8),
        )


def compute_feature_stats(
    df: pd.DataFrame,
    feature_cols: List[str],
    verbose: bool = True,
) -> FeatureScaler:
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"feature columns missing in the data: {missing_cols}")

    values = df[feature_cols].values.astype(np.float32)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)

    mean = np.nan_to_num(mean, nan=0.0)
    std = np.nan_to_num(std, nan=1.0)

    if verbose:
        zero_var_cols = [feature_cols[i] for i in range(len(feature_cols)) if std[i] < 1e-8]
        if zero_var_cols:
            print(f"\n[warning] feature columns with zero variance:")
            for col in zero_var_cols[:10]:
                print(f"  - {col}")
            if len(zero_var_cols) > 10:
                print(f"  ... and {len(zero_var_cols)-10} more")

    return FeatureScaler(
        feature_cols=feature_cols,
        mean=mean,
        std=std,
    )


def validate_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    verbose: bool = True,
) -> Tuple[List[str], Dict[str, Any]]:
    info = {
        "total_features": len(feature_cols),
        "missing_cols": [],
        "zero_var_cols": [],
        "all_nan_cols": [],
    }

    valid_cols = []

    for col in feature_cols:
        if col not in df.columns:
            info["missing_cols"].append(col)
            continue

        values = df[col].values

        if np.all(np.isnan(values)):
            info["all_nan_cols"].append(col)
            continue

        valid_values = values[~np.isnan(values)]
        if len(valid_values) > 0 and np.std(valid_values) < 1e-10:
            info["zero_var_cols"].append(col)

        valid_cols.append(col)

    if verbose:
        print(f"\n[features]")
        print(f"  features: {info['total_features']}")
        print(f"  valid features: {len(valid_cols)}")

        if info["missing_cols"]:
            print(f"  missing columns ({len(info['missing_cols'])}): {info['missing_cols'][:5]}...")

        if info["all_nan_cols"]:
            print(f"  columns without values ({len(info['all_nan_cols'])}): {info['all_nan_cols'][:5]}...")

        if info["zero_var_cols"]:
            print(f"  columns with zero variance ({len(info['zero_var_cols'])}): {info['zero_var_cols'][:5]}...")

    if info["missing_cols"]:
        raise ValueError(
            f"feature columns are missing: "
            f"{info['missing_cols']}"
        )

    return valid_cols, info


