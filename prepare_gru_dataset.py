#!/usr/bin/env python3
"""
GRU Dataset Preparation — Synthetic UAV Aero Piston Engine

CSV -> inspection -> leakage screening -> chronological/group split
-> training-only scaling -> categorical target encoding
-> leakage-free sliding windows -> saved artifacts + diagnostics.

IMPORTANT:
- This script DOES NOT train a GRU.
- It never uses ground-truth target columns as model inputs.
- It never creates a sequence across an Engine/Flight/Cycle boundary.
- For the supplied single-engine dataset, flights are split chronologically
  to avoid future-to-past contamination.
"""

from __future__ import annotations

import json
import pickle
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ============================================================
# CONFIGURATION — edit these values first
# ============================================================
CSV_PATH = "data/synthetic_uav_aero_piston_engine_run_to_failure-3.csv"
OUTPUT_DIR = "prepared_gru_dataset"

SEQUENCE_LENGTH = 30

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# Primary GRU task. Keep this as RUL_Cycles for the first RUL model.
# You may later change it to RUL_Hours or another valid target.
TARGET_COLUMNS = ["RUL_Cycles"]

# Optional categorical targets to encode/save for later multi-task models.
# They are NOT fed into the GRU as input features.
OPTIONAL_CATEGORICAL_TARGETS = [
    "Health_State",
    "Fault_Type",
    "Failure_Mode",
]

# Target columns that must never become model inputs.
KNOWN_TARGET_NAMES = {
    "Health_Index",
    "Health_State",
    "Fault_Type",
    "Fault_Severity",
    "Degradation_Level",
    "Degradation_Phase",
    "Warning_Level",
    "Failure_Mode",
    "RUL_Cycles",
    "RUL_Hours",
    "Anomaly_Flag",
    "Sensor_Fault",
    "Sensor_Fault_Flag",
    "Maintenance_Flag",
}

# Identifier / metadata columns. Matching is case-insensitive.
IDENTIFIER_NAMES = {
    "engine_id",
    "flight_id",
    "cycle",
    "timestamp",
    "time_seconds",
    "time_step",
    "timestep",
    "trajectory_id",
    "run_id",
}

# Explicitly non-predictive metadata/context columns.
# Flight_Phase is useful context, but this baseline excludes it because
# the first GRU version uses numerical telemetry only. Change if desired.
CONTEXT_NAMES = {
    "flight_phase",
}

# Do not feed these obvious metadata variables to the model.
# Cycle is especially important: in a single complete run-to-failure
# dataset, Cycle is an almost direct life-position/RUL proxy.
EXCLUDE_EXTRA_NAMES = {
    "engine_id",
    "flight_id",
    "cycle",
    "timestamp",
    "time_seconds",
    "time_step",
    "timestep",
    "trajectory_id",
    "run_id",
    "flight_phase",
}


# ============================================================
# Utilities
# ============================================================
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_name(name: str) -> str:
    return str(name).strip().lower()


def existing_by_normalized_name(df: pd.DataFrame, names: set[str]) -> list[str]:
    wanted = {norm_name(x) for x in names}
    return [c for c in df.columns if norm_name(c) in wanted]


def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if pd.isna(value):
        return None
    return value


def choose_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {norm_name(c): c for c in df.columns}
    for candidate in candidates:
        if norm_name(candidate) in lookup:
            return lookup[norm_name(candidate)]
    return None


def make_group_columns(df: pd.DataFrame) -> list[str]:
    """
    Build the strongest available trajectory boundary:
    Engine_ID -> Flight_ID -> Cycle, using only columns that exist.
    """
    groups = []
    for candidates in [
        ["Engine_ID", "engine_id"],
        ["Flight_ID", "flight_id"],
        ["Cycle", "cycle"],
        ["Trajectory_ID", "trajectory_id"],
        ["Run_ID", "run_id"],
    ]:
        col = choose_existing(df, candidates)
        if col and col not in groups:
            groups.append(col)

    # For the supplied dataset this becomes Engine_ID + Flight_ID + Cycle.
    # Cycle and Flight_ID are both repeated at every second, so this is safe.
    return groups


def inspect_dataset(df: pd.DataFrame) -> dict:
    print_section("1. DATASET INSPECTION")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nColumn names:")
    for c in df.columns:
        print(f"  - {c}")

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(4)
    miss_table = pd.DataFrame({"missing": missing, "missing_pct": missing_pct})
    print(miss_table[miss_table["missing"] > 0].sort_values("missing", ascending=False).to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum():,}")

    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print("\nUnique values for categorical columns:")
    categorical_uniques = {}
    for c in categorical_cols:
        vals = df[c].dropna().unique()
        categorical_uniques[c] = [json_safe(v) for v in vals.tolist()]
        preview = categorical_uniques[c][:50]
        suffix = " ..." if len(vals) > 50 else ""
        print(f"  {c}: {preview}{suffix}")

    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    print("\nMinimum / maximum for numerical columns:")
    if numerical_cols:
        numeric_ranges = df[numerical_cols].agg(["min", "max"]).T
        print(numeric_ranges.to_string())

    identifier_cols = [
        c for c in df.columns
        if norm_name(c) in IDENTIFIER_NAMES
    ]
    print("\nTrajectory identifier cardinalities:")
    identifier_cardinality = {}
    for c in identifier_cols:
        n = df[c].nunique(dropna=True)
        identifier_cardinality[c] = int(n)
        print(f"  {c}: {n:,} unique values")

    timestamp_col = choose_existing(df, ["Timestamp", "timestamp", "DateTime", "datetime"])
    sequential_info = {"timestamp_column": timestamp_col}

    if timestamp_col:
        ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        sequential_info["timestamp_parse_failures"] = int(ts.isna().sum())
        d = ts.sort_values().diff().dropna()
        sequential_info["global_timestamp_unique"] = bool(ts.is_unique)
        sequential_info["global_positive_steps"] = bool((d > pd.Timedelta(0)).all()) if len(d) else True
        print("\nTimestamp sequence:")
        print(f"  Parse failures: {sequential_info['timestamp_parse_failures']:,}")
        print(f"  Unique timestamps: {sequential_info['global_timestamp_unique']}")
        print(f"  Globally increasing after sort: {sequential_info['global_positive_steps']}")

    time_col = choose_existing(df, ["Time_Seconds", "time_seconds", "Time_Step", "time_step", "Timestep"])
    if time_col:
        print(f"\nWithin-trajectory time-step column detected: {time_col}")

    group_cols = make_group_columns(df)
    sequential_info["group_columns"] = group_cols

    if group_cols:
        n_trajectories = df.groupby(group_cols, dropna=False).ngroups
        print(f"Trajectory grouping columns: {group_cols}")
        print(f"Unique trajectories: {n_trajectories:,}")
    else:
        n_trajectories = 1
        print("No explicit trajectory identifier found; treating entire CSV as one trajectory.")

    engine_col = choose_existing(df, ["Engine_ID", "engine_id"])
    flight_col = choose_existing(df, ["Flight_ID", "flight_id"])
    cycle_col = choose_existing(df, ["Cycle", "cycle"])

    multi_engine = bool(engine_col and df[engine_col].nunique(dropna=True) > 1)
    multi_flight = bool(flight_col and df[flight_col].nunique(dropna=True) > 1)

    print(f"Multiple engines present: {multi_engine}")
    print(f"Multiple flights present: {multi_flight}")
    print(f"Multiple trajectories present: {n_trajectories > 1}")

    return {
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "identifier_cols": identifier_cols,
        "identifier_cardinality": identifier_cardinality,
        "sequential_info": sequential_info,
        "group_cols": group_cols,
        "n_trajectories": n_trajectories,
    }


def identify_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], dict]:
    print_section("2. FEATURE / TARGET IDENTIFICATION")

    available_target_cols = [
        c for c in df.columns
        if norm_name(c) in {norm_name(x) for x in KNOWN_TARGET_NAMES}
    ]

    # Explicitly requested target(s), only if they actually exist.
    selected_targets = []
    missing_requested_targets = []
    for target in TARGET_COLUMNS:
        col = choose_existing(df, [target])
        if col is None:
            missing_requested_targets.append(target)
        else:
            selected_targets.append(col)

    if missing_requested_targets:
        raise ValueError(
            f"Requested target(s) not found in CSV: {missing_requested_targets}. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Metadata / identifiers.
    metadata = []
    for c in df.columns:
        n = norm_name(c)
        if n in IDENTIFIER_NAMES:
            metadata.append(c)

    # Context is excluded in baseline but reported separately.
    context = existing_by_normalized_name(df, CONTEXT_NAMES)

    # Everything numeric that is not target/metadata/context becomes a baseline input.
    # Object columns are excluded unless the user explicitly adds an encoding strategy.
    excluded = set(metadata) | set(context) | set(available_target_cols)

    numeric_inputs = [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in excluded
    ]

    # Extra protection: names containing obvious target semantics.
    leakage_name_tokens = (
        "rul", "health", "fault", "failure", "degradation",
        "warning", "severity", "anomaly", "maintenance"
    )
    suspected_by_name = [
        c for c in numeric_inputs
        if any(token in norm_name(c) for token in leakage_name_tokens)
    ]
    for c in suspected_by_name:
        excluded.add(c)
    input_features = [c for c in numeric_inputs if c not in excluded]

    # All non-input columns are shown with reasons.
    exclusion_reasons = {}
    for c in df.columns:
        if c in input_features:
            continue
        n = norm_name(c)
        if c in selected_targets or n in {norm_name(x) for x in KNOWN_TARGET_NAMES}:
            reason = "Ground-truth/target label; excluded from model inputs."
        elif n in IDENTIFIER_NAMES:
            reason = "Identifier/metadata; excluded to prevent trajectory/life-position leakage."
        elif n in CONTEXT_NAMES:
            reason = "Categorical flight context; excluded from the numeric baseline."
        elif c in suspected_by_name:
            reason = "Potential target/leakage semantic detected in column name."
        else:
            reason = "Not selected as a numerical telemetry input."
        exclusion_reasons[c] = reason

    print("\nINPUT FEATURES:")
    print(input_features)

    print("\nTARGETS:")
    print(selected_targets)

    print("\nEXCLUDED COLUMNS:")
    print(list(exclusion_reasons.keys()))

    print("\nExclusion reasons:")
    for c, reason in exclusion_reasons.items():
        print(f"  {c}: {reason}")

    print("\nAvailable ground-truth columns actually present:")
    print(available_target_cols)

    return input_features, selected_targets, list(exclusion_reasons.keys()), exclusion_reasons


def leakage_checks(
    df: pd.DataFrame,
    input_features: list[str],
    targets: list[str],
    group_cols: list[str],
) -> list[str]:
    print_section("3. LEAKAGE CHECKS")
    warnings_found = []

    overlap = set(input_features) & set(targets)
    if overlap:
        warnings_found.append(f"TARGET/INPUT OVERLAP: {sorted(overlap)}")

    # Any known target variable in input is a hard error.
    known_overlap = set(input_features) & {
        c for c in df.columns
        if norm_name(c) in {norm_name(x) for x in KNOWN_TARGET_NAMES}
    }
    if known_overlap:
        warnings_found.append(
            f"KNOWN GROUND-TRUTH COLUMN USED AS INPUT: {sorted(known_overlap)}"
        )

    # Constant/near-constant columns can sometimes be artifacts.
    for c in input_features:
        nunique = df[c].nunique(dropna=True)
        if nunique <= 1:
            warnings_found.append(f"INPUT IS CONSTANT: {c}")

    # Exact numeric identity/correlation check against target.
    for t in targets:
        if not pd.api.types.is_numeric_dtype(df[t]):
            continue
        y = pd.to_numeric(df[t], errors="coerce")
        for x in input_features:
            s = pd.to_numeric(df[x], errors="coerce")
            valid = s.notna() & y.notna()
            if valid.sum() < 100:
                continue
            corr = s[valid].corr(y[valid])
            if pd.notna(corr) and abs(corr) > 0.99999:
                warnings_found.append(
                    f"POTENTIAL DIRECT LEAKAGE: {x} has |corr|={abs(corr):.6f} with {t}"
                )

    # Cycle is a known direct life-position proxy in a single run-to-failure dataset.
    cycle_col = choose_existing(df, ["Cycle", "cycle"])
    engine_col = choose_existing(df, ["Engine_ID", "engine_id"])
    if cycle_col and engine_col and df[engine_col].nunique(dropna=True) == 1:
        warnings_found.append(
            "SINGLE-ENGINE DATASET: Cycle is an exact life-position proxy and is excluded."
        )

    # Fault_Type in the supplied CSV can be completely missing because a literal
    # "None" was parsed as NaN by pandas. Do not fabricate labels.
    fault_col = choose_existing(df, ["Fault_Type", "fault_type"])
    if fault_col:
        if df[fault_col].isna().all():
            warnings_found.append(
                "FAULT_TYPE IS 100% MISSING IN THE CSV. The preparation script will NOT "
                "invent or reconstruct fault labels."
            )
        elif df[fault_col].isna().any():
            warnings_found.append(
                f"{fault_col} contains {int(df[fault_col].isna().sum()):,} missing rows."
            )

    print("Leakage warnings:")
    if warnings_found:
        for w in warnings_found:
            print(f"  WARNING: {w}")
    else:
        print("  None detected by the automated checks.")

    print("\nImportant split rule:")
    print("  Overlapping windows are NEVER randomly split.")
    print("  Splitting occurs at flight/trajectory boundaries before window generation.")
    return warnings_found


def sort_and_validate_time(
    df: pd.DataFrame,
    group_cols: list[str],
) -> tuple[pd.DataFrame, str | None]:
    print_section("4. TIME-SERIES ORDERING")

    timestamp_col = choose_existing(df, ["Timestamp", "timestamp", "DateTime", "datetime"])
    time_col = choose_existing(df, ["Time_Seconds", "time_seconds", "Time_Step", "time_step", "Timestep"])

    sort_cols = []
    for c in group_cols:
        if c in df.columns and c not in sort_cols:
            sort_cols.append(c)

    if time_col:
        sort_cols.append(time_col)
    elif timestamp_col:
        sort_cols.append(timestamp_col)

    if not sort_cols:
        raise ValueError("Could not identify a usable time-order column.")

    out = df.copy()

    if timestamp_col:
        out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="coerce")
        if out[timestamp_col].isna().any():
            raise ValueError(f"Timestamp column {timestamp_col} contains unparseable values.")

    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Check within-group monotonicity.
    boundary_warnings = []
    if group_cols:
        for key, g in out.groupby(group_cols, sort=False, dropna=False):
            if time_col:
                vals = pd.to_numeric(g[time_col], errors="coerce").to_numpy()
                if len(vals) > 1 and not np.all(np.diff(vals) >= 0):
                    boundary_warnings.append(f"Non-monotonic {time_col} in trajectory {key}")
            elif timestamp_col:
                vals = g[timestamp_col].to_numpy()
                if len(vals) > 1 and not np.all(vals[1:] >= vals[:-1]):
                    boundary_warnings.append(f"Non-monotonic timestamp in trajectory {key}")
            if boundary_warnings:
                break

    if boundary_warnings:
        for w in boundary_warnings:
            print(f"WARNING: {w}")
    else:
        print(f"Sorted by: {sort_cols}")
        print("Within-trajectory time order appears sequential.")

    return out, time_col


def rlu_report(df: pd.DataFrame, group_cols: list[str]) -> dict:
    print_section("5. RUL QUALITY CHECK")

    rul_col = choose_existing(df, ["RUL_Cycles", "rul_cycles"])
    rul_hours_col = choose_existing(df, ["RUL_Hours", "rul_hours"])

    if rul_col is None:
        raise ValueError("RUL_Cycles is not present. Cannot prepare the requested RUL target.")

    rul = pd.to_numeric(df[rul_col], errors="coerce")
    print(f"{rul_col}:")
    print(f"  Missing: {int(rul.isna().sum()):,}")
    print(f"  Minimum: {rul.min()}")
    print(f"  Maximum: {rul.max()}")
    print(f"  Unique values: {rul.nunique(dropna=True):,}")
    print(f"  Repeated values: {rul.duplicated().sum():,}")

    if rul_hours_col:
        rh = pd.to_numeric(df[rul_hours_col], errors="coerce")
        print(f"\n{rul_hours_col}:")
        print(f"  Missing: {int(rh.isna().sum()):,}")
        print(f"  Minimum: {rh.min()}")
        print(f"  Maximum: {rh.max()}")
        print(f"  Unique values: {rh.nunique(dropna=True):,}")

    monotonic_by_group = True
    bad_groups = []
    if group_cols:
        for key, g in df.groupby(group_cols, sort=False, dropna=False):
            vals = pd.to_numeric(g[rul_col], errors="coerce").dropna().to_numpy()
            if len(vals) > 1 and not np.all(np.diff(vals) <= 1e-9):
                monotonic_by_group = False
                bad_groups.append(str(key))
                if len(bad_groups) >= 10:
                    break
    else:
        vals = rul.dropna().to_numpy()
        monotonic_by_group = bool(len(vals) <= 1 or np.all(np.diff(vals) <= 1e-9))

    print(f"\nRUL monotonically non-increasing within trajectories: {monotonic_by_group}")
    if bad_groups:
        print("Example inconsistent trajectories:")
        for x in bad_groups:
            print(f"  {x}")

    if rul.isna().any():
        print("WARNING: RUL contains missing values. Sequences with missing target values will be dropped.")
    if not monotonic_by_group:
        print("WARNING: RUL is not monotonically decreasing within at least one trajectory.")

    # Exact zero check.
    zero_count = int((rul == 0).sum())
    print(f"Rows with RUL_Cycles == 0: {zero_count:,}")
    if zero_count == 0:
        print("WARNING: No RUL_Cycles=0 row exists; verify the failure endpoint before training.")

    return {
        "rul_column": rul_col,
        "rul_hours_column": rul_hours_col,
        "min": json_safe(rul.min()),
        "max": json_safe(rul.max()),
        "unique_values": int(rul.nunique(dropna=True)),
        "monotonic_within_trajectories": bool(monotonic_by_group),
        "zero_count": zero_count,
        "warning_bad_groups": bad_groups,
    }


def split_groups_chronologically(
    df: pd.DataFrame,
    group_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    For the supplied single-engine dataset, use chronological Flight_ID groups.
    This avoids future observations appearing in training while earlier life
    is reserved for validation/test.
    """
    groups = df[group_col].drop_duplicates().tolist()
    n = len(groups)

    train_n = max(1, int(np.floor(n * TRAIN_RATIO)))
    val_n = max(1, int(np.floor(n * VAL_RATIO)))
    if train_n + val_n >= n:
        val_n = max(1, n - train_n - 1)
    test_n = n - train_n - val_n
    if test_n < 1:
        raise ValueError("Split ratios leave no test flights.")

    train_groups = groups[:train_n]
    val_groups = groups[train_n:train_n + val_n]
    test_groups = groups[train_n + val_n:]

    train = df[df[group_col].isin(train_groups)].copy()
    val = df[df[group_col].isin(val_groups)].copy()
    test = df[df[group_col].isin(test_groups)].copy()

    info = {
        "strategy": "chronological flight split",
        "group_column": group_col,
        "train_groups": [json_safe(x) for x in train_groups],
        "val_groups": [json_safe(x) for x in val_groups],
        "test_groups": [json_safe(x) for x in test_groups],
    }

    return train, val, test, info


def split_trajectories(
    df: pd.DataFrame,
    group_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    print_section("6. TRAIN / VALIDATION / TEST SPLIT")

    engine_col = choose_existing(df, ["Engine_ID", "engine_id"])
    flight_col = choose_existing(df, ["Flight_ID", "flight_id"])
    trajectory_group = flight_col or (group_cols[-1] if group_cols else None)

    if trajectory_group is None:
        raise ValueError("No flight/trajectory grouping column is available.")

    # One engine + many flights: chronological flight split is preferable to
    # random window splitting for RUL, because it respects life progression.
    if engine_col and df[engine_col].nunique(dropna=True) == 1 and flight_col:
        train, val, test, info = split_groups_chronologically(df, flight_col)
    else:
        # For multiple independent engines, split engines chronologically by
        # sorted identifier. This keeps all windows from an engine together.
        if engine_col and df[engine_col].nunique(dropna=True) > 1:
            engines = sorted(df[engine_col].dropna().unique().tolist())
            n = len(engines)
            train_n = max(1, int(np.floor(n * TRAIN_RATIO)))
            val_n = max(1, int(np.floor(n * VAL_RATIO)))
            if train_n + val_n >= n:
                val_n = max(1, n - train_n - 1)
            train_eng = engines[:train_n]
            val_eng = engines[train_n:train_n + val_n]
            test_eng = engines[train_n + val_n:]
            train = df[df[engine_col].isin(train_eng)].copy()
            val = df[df[engine_col].isin(val_eng)].copy()
            test = df[df[engine_col].isin(test_eng)].copy()
            info = {
                "strategy": "engine-group split",
                "group_column": engine_col,
                "train_groups": train_eng,
                "val_groups": val_eng,
                "test_groups": test_eng,
            }
        else:
            # Last-resort trajectory group split.
            groups = df[trajectory_group].drop_duplicates().tolist()
            n = len(groups)
            train_n = max(1, int(np.floor(n * TRAIN_RATIO)))
            val_n = max(1, int(np.floor(n * VAL_RATIO)))
            if train_n + val_n >= n:
                val_n = max(1, n - train_n - 1)
            train_groups = groups[:train_n]
            val_groups = groups[train_n:train_n + val_n]
            test_groups = groups[train_n + val_n:]
            train = df[df[trajectory_group].isin(train_groups)].copy()
            val = df[df[trajectory_group].isin(val_groups)].copy()
            test = df[df[trajectory_group].isin(test_groups)].copy()
            info = {
                "strategy": "chronological trajectory-group split",
                "group_column": trajectory_group,
                "train_groups": train_groups,
                "val_groups": val_groups,
                "test_groups": test_groups,
            }

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("One of train/validation/test splits is empty.")

    print(f"Strategy: {info['strategy']}")
    print(f"Train rows: {len(train):,}")
    print(f"Validation rows: {len(val):,}")
    print(f"Test rows: {len(test):,}")

    def print_groups(name, values):
        vals = list(values)
        if len(vals) <= 30:
            print(f"{name} groups ({len(vals)}): {vals}")
        else:
            print(f"{name} groups: {len(vals)} total; first 10={vals[:10]}, last 5={vals[-5:]}")

    print_groups("TRAIN", info["train_groups"])
    print_groups("VALIDATION", info["val_groups"])
    print_groups("TEST", info["test_groups"])

    return train, val, test, info


def fit_scaler_on_training(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    input_features: list[str],
    output_dir: Path,
):
    print_section("7. NORMALIZATION")

    scaler = StandardScaler()

    # Numeric imputation is fit ONLY on training data.
    medians = train[input_features].median(numeric_only=True)
    if medians.isna().any():
        bad = medians[medians.isna()].index.tolist()
        raise ValueError(f"Training feature(s) have no usable median: {bad}")

    train_x = train[input_features].copy().fillna(medians)
    val_x = val[input_features].copy().fillna(medians)
    test_x = test[input_features].copy().fillna(medians)

    scaler.fit(train_x)

    train_scaled = scaler.transform(train_x).astype(np.float32)
    val_scaled = scaler.transform(val_x).astype(np.float32)
    test_scaled = scaler.transform(test_x).astype(np.float32)

    # Save scaler + training medians as one inference artifact.
    scaler_bundle = {
        "scaler": scaler,
        "feature_medians": medians.to_dict(),
        "feature_names": input_features,
    }
    with open(output_dir / "scaler.joblib", "wb") as f:
        pickle.dump(scaler_bundle, f)

    print(f"Scaler: StandardScaler")
    print(f"Fitted ONLY on training rows: {len(train):,}")
    print("Validation/test transformed using the training-fitted scaler.")
    print("Missing numeric inputs: filled with training-set medians.")
    print("Targets are NOT normalized in this baseline.")

    return train_scaled, val_scaled, test_scaled, scaler_bundle


def fit_categorical_encoders(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> dict:
    print_section("8. CATEGORICAL TARGET ENCODING")

    encoders = {}
    mappings = {}

    for requested in OPTIONAL_CATEGORICAL_TARGETS:
        col = choose_existing(train, [requested])
        if col is None:
            continue

        # Do not silently invent categories. Missing target labels remain -1.
        train_values = train[col].dropna().astype(str)
        if train_values.empty:
            print(f"{col}: all training labels are missing; encoder not created.")
            continue

        encoder = LabelEncoder()
        encoder.fit(train_values)

        mapping = {str(label): int(i) for i, label in enumerate(encoder.classes_)}
        encoders[col] = encoder
        mappings[col] = mapping

        print(f"\n{col} mapping:")
        for label, idx in mapping.items():
            print(f"  {label} -> {idx}")

        for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
            unknown = set(split_df[col].dropna().astype(str).unique()) - set(mapping.keys())
            if unknown:
                warnings.warn(
                    f"{col}: {split_name} contains unseen categories {sorted(unknown)}. "
                    "They will be encoded as -1 for saved auxiliary labels."
                )

    with open(output_dir / "label_encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)

    with open(output_dir / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)

    if not mappings:
        print("No categorical target encoders were created.")
    return {"encoders": encoders, "mappings": mappings}


def encode_auxiliary_targets(
    df: pd.DataFrame,
    mappings: dict,
) -> dict[str, np.ndarray]:
    out = {}
    for col, mapping in mappings.items():
        vals = df[col].astype("string")
        arr = np.full(len(df), -1, dtype=np.int64)
        valid = vals.notna().to_numpy()
        arr[valid] = vals[valid].map(mapping).to_numpy(dtype=np.int64)
        out[col] = arr
    return out


def make_sequences(
    split_df: pd.DataFrame,
    scaled_features: np.ndarray,
    input_features: list[str],
    targets: list[str],
    group_cols: list[str],
    seq_len: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """
    Create windows independently inside each trajectory group.

    The target is taken at the final timestep:
      t ... t+seq_len-1 -> target at t+seq_len-1
    """
    if len(split_df) != len(scaled_features):
        raise ValueError("Scaled feature array and dataframe have different lengths.")

    X_parts = []
    y_parts = {t: [] for t in targets}
    kept = 0
    dropped_missing_target = 0

    # Use the strongest available boundary. Engine + Flight + Cycle is safe
    # for the supplied dataset.
    if group_cols:
        grouped = split_df.groupby(group_cols, sort=False, dropna=False)
    else:
        grouped = [(None, split_df)]

    for _, g in grouped:
        indices = g.index.to_numpy()
        # split_df was reset/selected; indexes must map directly to scaled array.
        # We therefore require a RangeIndex here.
        positions = np.arange(len(g))
        # g.index corresponds to row positions only if split_df was reset.
        # This function is called after reset_index, so use positional order.
        feature_block = scaled_features[g.index.to_numpy()]

        if len(feature_block) < seq_len:
            continue

        target_blocks = {}
        for t in targets:
            target_blocks[t] = g[t].to_numpy()

        for start in range(0, len(g) - seq_len + 1):
            end = start + seq_len
            y_values = {}
            bad = False

            for t in targets:
                value = target_blocks[t][end - 1]
                if pd.isna(value):
                    bad = True
                    break
                y_values[t] = value

            if bad:
                dropped_missing_target += 1
                continue

            X_parts.append(feature_block[start:end])
            for t in targets:
                y_parts[t].append(y_values[t])
            kept += 1

    if not X_parts:
        raise ValueError("No sequences were created. Check sequence length and trajectory sizes.")

    X = np.stack(X_parts).astype(np.float32)
    y = {}
    for t in targets:
        arr = np.asarray(y_parts[t])
        if pd.api.types.is_numeric_dtype(split_df[t]):
            y[t] = arr.astype(np.float32)
        else:
            y[t] = arr

    info = {
        "sequences": int(len(X)),
        "dropped_missing_target_windows": int(dropped_missing_target),
        "sequence_length": int(seq_len),
        "n_features": int(len(input_features)),
        "X_shape": list(X.shape),
        "y_shapes": {k: list(v.shape) for k, v in y.items()},
    }
    return X, y, info


def reset_split(split: pd.DataFrame) -> pd.DataFrame:
    return split.reset_index(drop=True)


def make_auxiliary_label_sequences(
    split_df: pd.DataFrame,
    aux_labels: dict[str, np.ndarray],
    group_cols: list[str],
    seq_len: int,
) -> dict[str, np.ndarray]:
    """
    Save categorical labels at the final timestep of each GRU window.
    Unknown/missing = -1. This is for future multi-task use only.
    """
    result = {}
    if not aux_labels:
        return result

    # aux_labels are positional arrays for the split.
    if group_cols:
        grouped = split_df.groupby(group_cols, sort=False, dropna=False)
    else:
        grouped = [(None, split_df)]

    positions_by_group = []
    offset = 0
    for _, g in grouped:
        n = len(g)
        positions_by_group.append((offset, n))
        offset += n

    for col, arr in aux_labels.items():
        out = []
        for offset, n in positions_by_group:
            if n < seq_len:
                continue
            for start in range(n - seq_len + 1):
                out.append(arr[offset + start + seq_len - 1])
        result[col] = np.asarray(out, dtype=np.int64)
    return result


def save_split_npz(
    path: Path,
    X: np.ndarray,
    y: dict[str, np.ndarray],
    aux_y: dict[str, np.ndarray],
) -> None:
    payload = {"X": X}
    for k, v in y.items():
        payload[f"y_{k}"] = v
    for k, v in aux_y.items():
        payload[f"aux_{k}"] = v
    np.savez_compressed(path, **payload)


def representative_trajectory_plots(
    df: pd.DataFrame,
    output_dir: Path,
    group_cols: list[str],
) -> None:
    print_section("9. DIAGNOSTIC PLOTS")

    plot_specs = [
        ("RPM", "RPM", "Representative RPM trajectory"),
        ("EGT_C", "°C", "Representative EGT trajectory"),
        ("CHT_C", "°C", "Representative CHT trajectory"),
        ("Oil_Pressure_bar", "bar", "Representative oil-pressure trajectory"),
        ("Vibration_g", "g", "Representative vibration trajectory"),
        ("RUL_Cycles", "cycles", "RUL trajectory"),
    ]

    # Pick one complete flight from the middle of life for sensor trajectories.
    flight_col = choose_existing(df, ["Flight_ID", "flight_id"])
    if flight_col:
        unique_flights = df[flight_col].drop_duplicates().tolist()
        representative_flight = unique_flights[len(unique_flights) // 2]
        rep = df[df[flight_col] == representative_flight].copy()
    else:
        rep = df.copy()

    time_col = choose_existing(df, ["Time_Seconds", "time_seconds"])
    if time_col is None:
        time_axis = np.arange(len(rep))
        x_label = "sample"
    else:
        time_axis = rep[time_col].to_numpy()
        x_label = "Time (s)"

    for col, unit, title in plot_specs:
        if col not in df.columns:
            print(f"Skipping {col}: column not present.")
            continue
        values = pd.to_numeric(rep[col], errors="coerce")
        if values.notna().sum() == 0:
            print(f"Skipping {col}: no usable values.")
            continue

        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, values)
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(f"{col} ({unit})")
        plt.tight_layout()
        plt.savefig(output_dir / f"{col}_trajectory.png", dpi=150)
        plt.close()

    for col, filename, title in [
        ("Health_State", "health_state_distribution.png", "Health-state distribution"),
        ("Fault_Type", "fault_type_distribution.png", "Fault-type distribution"),
    ]:
        if col not in df.columns:
            print(f"Skipping {col}: column not present.")
            continue

        counts = df[col].astype("string").fillna("<MISSING>").value_counts()
        plt.figure(figsize=(10, 5))
        counts.plot(kind="bar")
        plt.title(title)
        plt.xlabel(col)
        plt.ylabel("Observations")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()

    print(f"Plots saved under: {output_dir}")


def save_metadata(
    output_dir: Path,
    df: pd.DataFrame,
    inspection: dict,
    input_features: list[str],
    targets: list[str],
    excluded: list[str],
    exclusion_reasons: dict,
    leakage_warnings: list[str],
    split_info: dict,
    rul_info: dict,
    encoder_info: dict,
    sequence_infos: dict,
) -> None:
    metadata = {
        "configuration": {
            "CSV_PATH": CSV_PATH,
            "SEQUENCE_LENGTH": SEQUENCE_LENGTH,
            "TRAIN_RATIO": TRAIN_RATIO,
            "VAL_RATIO": VAL_RATIO,
            "TEST_RATIO": TEST_RATIO,
            "RANDOM_SEED": RANDOM_SEED,
            "TARGET_COLUMNS": TARGET_COLUMNS,
        },
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": df.columns.tolist(),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        },
        "input_features": input_features,
        "targets": targets,
        "excluded_columns": excluded,
        "exclusion_reasons": exclusion_reasons,
        "leakage_warnings": leakage_warnings,
        "inspection": inspection,
        "rul_quality": rul_info,
        "split": split_info,
        "categorical_label_mappings": encoder_info["mappings"],
        "sequence_generation": sequence_infos,
        "notes": [
            "No GRU is trained by this script.",
            "Target/ground-truth variables are excluded from model inputs.",
            "Scaler is fitted only on training rows.",
            "Windows are generated only inside trajectory boundaries.",
            "For the supplied single-engine dataset, flights are split chronologically.",
            "Cycle and Timestamp are excluded because they expose life position.",
            "RUL values are never fabricated or modified.",
        ],
    }

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=json_safe)

    # Human-readable text summary.
    with open(output_dir / "preparation_report.txt", "w", encoding="utf-8") as f:
        f.write("GRU DATASET PREPARATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Rows: {len(df):,}\n")
        f.write(f"Columns: {len(df.columns)}\n")
        f.write(f"Sequence length: {SEQUENCE_LENGTH}\n")
        f.write(f"Input features ({len(input_features)}): {input_features}\n")
        f.write(f"Targets: {targets}\n\n")
        f.write("EXCLUDED COLUMNS\n")
        for c in excluded:
            f.write(f"- {c}: {exclusion_reasons[c]}\n")

        f.write("\nSPLIT\n")
        f.write(json.dumps(split_info, indent=2, default=json_safe))

        f.write("\n\nRUL QUALITY\n")
        f.write(json.dumps(rul_info, indent=2, default=json_safe))

        f.write("\n\nCATEGORICAL LABEL MAPPINGS\n")
        f.write(json.dumps(encoder_info["mappings"], indent=2, ensure_ascii=False))

        f.write("\n\nLEAKAGE WARNINGS\n")
        for w in leakage_warnings:
            f.write(f"- {w}\n")

        f.write("\n\nSEQUENCE SHAPES\n")
        f.write(json.dumps(sequence_infos, indent=2, default=json_safe))


def main() -> None:
    seed_everything(RANDOM_SEED)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_file = Path(CSV_PATH)
    if not csv_file.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_file.resolve()}\n"
            "Set CSV_PATH at the top of the script."
        )

    print_section("GRU DATASET PREPARATION START")
    print(f"CSV: {csv_file.resolve()}")
    print(f"Output directory: {output_dir.resolve()}")

    # Load actual CSV schema; no hard-coded schema is assumed.
    df = pd.read_csv(csv_file, low_memory=False)

    if df.empty:
        raise ValueError("CSV is empty.")

    inspection = inspect_dataset(df)

    input_features, targets, excluded, exclusion_reasons = identify_columns(df)

    if not input_features:
        raise ValueError("No numerical telemetry input features were selected.")

    group_cols = inspection["group_cols"]
    leakage_warnings = leakage_checks(df, input_features, targets, group_cols)

    df, time_col = sort_and_validate_time(df, group_cols)

    # Recompute group columns after sorting; only use columns that exist.
    group_cols = [c for c in group_cols if c in df.columns]

    rul_info = rlu_report(df, group_cols)

    # IMPORTANT: split BEFORE scaling and BEFORE window generation.
    train_df, val_df, test_df, split_info = split_trajectories(df, group_cols)

    # Reset indexes so positional scaled arrays map cleanly to each split.
    train_df = reset_split(train_df)
    val_df = reset_split(val_df)
    test_df = reset_split(test_df)

    train_scaled, val_scaled, test_scaled, scaler_bundle = fit_scaler_on_training(
        train_df, val_df, test_df, input_features, output_dir
    )

    encoder_info = fit_categorical_encoders(
        train_df, val_df, test_df, output_dir
    )

    # Auxiliary encoded labels are saved but are NOT the primary GRU input.
    train_aux = encode_auxiliary_targets(train_df, encoder_info["mappings"])
    val_aux = encode_auxiliary_targets(val_df, encoder_info["mappings"])
    test_aux = encode_auxiliary_targets(test_df, encoder_info["mappings"])

    # Group columns used for boundaries. They are present in every split.
    sequence_infos = {}

    X_train, y_train, train_seq_info = make_sequences(
        train_df, train_scaled, input_features, targets, group_cols, SEQUENCE_LENGTH
    )
    X_val, y_val, val_seq_info = make_sequences(
        val_df, val_scaled, input_features, targets, group_cols, SEQUENCE_LENGTH
    )
    X_test, y_test, test_seq_info = make_sequences(
        test_df, test_scaled, input_features, targets, group_cols, SEQUENCE_LENGTH
    )

    aux_y_train = make_auxiliary_label_sequences(
        train_df, train_aux, group_cols, SEQUENCE_LENGTH
    )
    aux_y_val = make_auxiliary_label_sequences(
        val_df, val_aux, group_cols, SEQUENCE_LENGTH
    )
    aux_y_test = make_auxiliary_label_sequences(
        test_df, test_aux, group_cols, SEQUENCE_LENGTH
    )

    sequence_infos["train"] = train_seq_info
    sequence_infos["val"] = val_seq_info
    sequence_infos["test"] = test_seq_info

    print_section("10. GRU SEQUENCE SUMMARY")
    print(f"Number of sequences: {len(X_train) + len(X_val) + len(X_test):,}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Number of input features: {len(input_features)}")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train[targets[0]].shape}")
    print(f"X_val shape:   {X_val.shape}")
    print(f"y_val shape:   {y_val[targets[0]].shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_test shape:  {y_test[targets[0]].shape}")

    # Save compressed numpy arrays.
    save_split_npz(output_dir / "train.npz", X_train, y_train, aux_y_train)
    save_split_npz(output_dir / "val.npz", X_val, y_val, aux_y_val)
    save_split_npz(output_dir / "test.npz", X_test, y_test, aux_y_test)

    # Save exact feature list for inference.
    with open(output_dir / "feature_list.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_features": input_features,
                "targets": targets,
                "excluded_columns": excluded,
            },
            f,
            indent=2,
        )

    # Save a small torch-format convenience artifact.
    # No model/training is performed.
    torch.save(
        {
            "X": torch.from_numpy(X_train),
            "y": {k: torch.from_numpy(v) for k, v in y_train.items()},
            "feature_names": input_features,
            "sequence_length": SEQUENCE_LENGTH,
        },
        output_dir / "train_tensors.pt",
    )
    torch.save(
        {
            "X": torch.from_numpy(X_val),
            "y": {k: torch.from_numpy(v) for k, v in y_val.items()},
            "feature_names": input_features,
            "sequence_length": SEQUENCE_LENGTH,
        },
        output_dir / "val_tensors.pt",
    )
    torch.save(
        {
            "X": torch.from_numpy(X_test),
            "y": {k: torch.from_numpy(v) for k, v in y_test.items()},
            "feature_names": input_features,
            "sequence_length": SEQUENCE_LENGTH,
        },
        output_dir / "test_tensors.pt",
    )

    save_metadata(
        output_dir,
        df,
        inspection,
        input_features,
        targets,
        excluded,
        exclusion_reasons,
        leakage_warnings,
        split_info,
        rul_info,
        encoder_info,
        sequence_infos,
    )

    representative_trajectory_plots(df, output_dir, group_cols)

    # Final sanity checks.
    assert X_train.ndim == 3
    assert X_val.ndim == 3
    assert X_test.ndim == 3
    assert X_train.shape[1] == SEQUENCE_LENGTH
    assert X_train.shape[2] == len(input_features)
    assert len(X_train) == len(y_train[targets[0]])
    assert len(X_val) == len(y_val[targets[0]])
    assert len(X_test) == len(y_test[targets[0]])
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    assert not np.isnan(X_test).any()

    print_section("PREPARATION COMPLETE")
    print(f"Artifacts written to: {output_dir.resolve()}")
    print("No GRU was trained.")
    print("Ready for the next stage: DataLoader -> GRU -> RUL regression.")
    print("\nPrimary target:", targets[0])
    print("Input tensor format: [batch, sequence_length, num_features]")


if __name__ == "__main__":
    main()
