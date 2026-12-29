"""Run sample-level Random Forest experiments (2023-2025).

Covers fixed and five-split same-year classification, majority-class
downsampling (10%-100%), and six-direction cross-year transfer with
transfer-loss calculation across all ten feature configurations.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

import re
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "complete_case"
DEFAULT_MANIFEST_DIR = ROOT / "data" / "manifests"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "rf_results"
YEARS = ("2023", "2024", "2025")
TASKS = ("Land", "Q", "X")
REPEATED_SPLIT_SEEDS = (42, 100, 2023, 888, 999)
S2_SUFFIXES = (
    "_Brightness", "_EVI", "_GCVI", "_Greenness", "_LSWI", "_NDVI",
    "_Wetness", "_blue", "_green", "_nir", "_red", "_swir1", "_swir2",
)
GROUP_ORDER = ("S2", "GSE-V1", "S1+S2+L8/9", "TESSERA", "ESD", "OLMoEarth")


def label_column_for_task(task: str) -> str:
    normalized = task.strip().lower()
    if normalized in {"land", "lu"}:
        return "landid"
    if normalized in {"q", "x"}:
        return "MCID"
    raise ValueError(f"Unsupported task: {task}")


def classify_column(column: str) -> str | None:
    if (
        "_" in column
        and column.split("_", 1)[0].isdigit()
        and not column.endswith("_multi")
        and column.endswith(S2_SUFFIXES)
    ):
        return "S2"
    if re.fullmatch(r"A\d{2}", column):
        return "GSE-V1"
    if column.endswith("_multi"):
        return "S1+S2+L8/9"
    if re.fullmatch(r"band_\d+_tes", column):
        return "TESSERA"
    if re.fullmatch(r"band_\d+_esd", column):
        return "ESD"
    if re.fullmatch(r"olmoearth_\d{3}", column):
        return "OLMoEarth"
    return None


def feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    groups = {name: [] for name in GROUP_ORDER}
    for column in columns:
        group = classify_column(column)
        if group is not None:
            groups[group].append(column)
    return groups


def get_s2_cols_rf(columns: list[str]) -> list[str]:
    return sorted(feature_groups(columns)["S2"])


def augment_with_unpacked_esd(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if all(col in table.columns for col in UNPACKED_ESD_COLUMNS):
        return table, list(UNPACKED_ESD_COLUMNS)
    esd_raw_cols = [f"band_{m}_esd" for m in range(1, 13)]
    if not all(col in table.columns for col in esd_raw_cols):
        return table, []
    unpacked = unpack_esd_official(table[esd_raw_cols].to_numpy()).reshape(len(table), 72)
    unp_df = pd.DataFrame(unpacked, columns=UNPACKED_ESD_COLUMNS, index=table.index)
    return pd.concat([table, unp_df], axis=1), list(UNPACKED_ESD_COLUMNS)


FEATURE_SET_ORDER = (
    "S2",
    "GSE-V1",
    "TESSERA",
    "ESD",
    "OLMoEarth",
    "S1+S2+L8/9",
    "S2+GSE-V1",
    "S2+TESSERA",
    "S2+ESD",
    "S2+OLMoEarth",
)
DEFAULT_FEATURE_SET_ORDER = FEATURE_SET_ORDER

# Official shuangchencc/ESD FSQ parameters (12 months x 6 dims = 72 continuous features)
FSQ_LEVELS = np.array([8, 8, 8, 5, 5, 5], dtype=np.int64)
FSQ_BASIS = np.cumprod(np.array([1, 8, 8, 8, 5, 5], dtype=np.int64))
FSQ_HALF_WIDTH = FSQ_LEVELS // 2
UNPACKED_ESD_COLUMNS = [f"esd_m{m:02d}_c{c}" for m in range(1, 13) for c in range(6)]


def unpack_esd_official(indices: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of shuangchencc/ESD Quantizer.indices_to_codes."""
    idx = np.asarray(indices, dtype=np.int64)[..., None]
    level_indices = (idx // FSQ_BASIS) % FSQ_LEVELS
    codes = (level_indices - FSQ_HALF_WIDTH) / FSQ_HALF_WIDTH
    return codes.astype(np.float32)


def _label_sort_key(value: str) -> tuple[int, str]:
    return (0, f"{int(value):08d}") if str(value).isdigit() else (1, str(value))


def feature_columns(columns: list[str], feature_set: str) -> list[str]:
    groups = feature_groups(columns)
    has_unpacked_esd = all(col in columns for col in UNPACKED_ESD_COLUMNS)
    if has_unpacked_esd:
        groups["ESD"] = list(UNPACKED_ESD_COLUMNS)
    if feature_set in groups:
        selected_groups = (feature_set,)
    elif feature_set == "S2+GSE-V1":
        selected_groups = ("S2", "GSE-V1")
    elif feature_set == "S2+TESSERA":
        selected_groups = ("S2", "TESSERA")
    elif feature_set == "S2+ESD":
        selected_groups = ("S2", "ESD")
    elif feature_set == "S2+OLMoEarth":
        selected_groups = ("S2", "OLMoEarth")
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")
    selected = []
    for group in selected_groups:
        if not groups[group]:
            raise ValueError(f"Feature group {group} is unavailable for feature set {feature_set}")
        selected.extend(groups[group])
    return selected


def available_feature_sets(
    train_columns: list[str],
    test_columns: list[str],
    feature_sets: tuple[str, ...] = FEATURE_SET_ORDER,
) -> tuple[str, ...]:
    available = []
    for feature_set in feature_sets:
        try:
            feature_columns(train_columns, feature_set)
            feature_columns(test_columns, feature_set)
        except ValueError:
            continue
        available.append(feature_set)
    return tuple(available)


def compute_metrics(y_true: list[str] | pd.Series, y_pred: list[str] | np.ndarray) -> dict[str, float]:
    true = [str(value) for value in y_true]
    pred = [str(value) for value in y_pred]
    labels = sorted(set(true), key=_label_sort_key)
    return {
        "OA": float(accuracy_score(true, pred)),
        "Kappa": float(cohen_kappa_score(true, pred, labels=labels)),
        "Macro_F1": float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
    }


def classwise_metrics(y_true: list[str] | pd.Series, y_pred: list[str] | np.ndarray) -> list[dict[str, float | str]]:
    true = [str(value) for value in y_true]
    pred = [str(value) for value in y_pred]
    labels = sorted(set(true), key=_label_sort_key)
    values = f1_score(true, pred, labels=labels, average=None, zero_division=0)
    return [{"class_label": label, "F1": float(value)} for label, value in zip(labels, values)]


def read_table(input_dir: Path, year: str, task: str) -> pd.DataFrame:
    path = input_dir / f"{year}_{task}_Merged_clean.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    label_column = label_column_for_task(task)
    table = pd.read_csv(path, low_memory=False)
    if label_column not in table.columns:
        raise ValueError(f"Missing label column {label_column} in {path}")
    table = table.copy()
    esd_raw_cols = [f"band_{m}_esd" for m in range(1, 13)]
    if all(col in table.columns for col in esd_raw_cols) and not all(col in table.columns for col in UNPACKED_ESD_COLUMNS):
        unpacked = unpack_esd_official(table[esd_raw_cols].to_numpy()).reshape(len(table), 72)
        unp_df = pd.DataFrame(unpacked, columns=UNPACKED_ESD_COLUMNS, index=table.index)
        table = pd.concat([table, unp_df], axis=1)
    table["__label"] = table[label_column].astype(str)
    table["__row_index"] = np.arange(len(table), dtype=np.int64)
    return table


def partition_from_manifest(
    table: pd.DataFrame,
    manifest: pd.DataFrame,
    year: str,
    task: str,
    partition: str,
    split_seed: int,
) -> pd.DataFrame:
    dataset = f"{year}_{task}"
    subset = manifest[
        (manifest["dataset"] == dataset)
        & (manifest["partition"] == partition)
        & (manifest["split_seed"] == split_seed)
    ].copy()
    if subset.empty:
        raise ValueError(f"No manifest rows for {dataset} {partition} seed={split_seed}")
    indices = subset["row_index"].astype(int).tolist()
    selected = table.iloc[indices].copy()
    expected = subset.sort_values("row_index")["label"].astype(str).tolist()
    actual = selected.sort_values("__row_index")["__label"].astype(str).tolist()
    if expected != actual:
        raise ValueError(f"Manifest labels do not match source table for {dataset} seed={split_seed}")
    return selected.reset_index(drop=True)


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, columns: list[str], n_estimators: int, n_jobs: int):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=n_jobs,
        class_weight=None,
    )
    model.fit(train_df[columns], train_df["__label"])
    prediction = model.predict(test_df[columns])
    return prediction


def few_shot_sample(train_df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    """Sample each class independently while retaining classes with <100 rows."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in train_df.groupby("__label", sort=False):
        if len(group) < 100:
            parts.append(group)
            continue
        sample_size = max(1, int(round(len(group) * ratio)))
        selected = rng.choice(group.index.to_numpy(), size=sample_size, replace=False)
        parts.append(group.loc[selected])
    return pd.concat(parts, axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)


def target_macro_f1(class_rows: list[dict[str, float | str]], task: str) -> float:
    """Manuscript primary F1: 7-class Macro-F1 for Land; 4-crop Crop Macro-F1 for X/Q."""
    if task == "Land":
        vals = [float(row["F1"]) for row in class_rows]
    else:
        vals = [float(row["F1"]) for row in class_rows if int(str(row["class_label"])) >= 10]
    return float(np.mean(vals)) if vals else 0.0


def evaluate_pair(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_set: str,
    n_estimators: int,
    n_jobs: int,
    task: str = "Land",
) -> tuple[dict, list[dict]]:
    columns = feature_columns(list(train_df.columns), feature_set)
    prediction = fit_predict(train_df, test_df, columns, n_estimators, n_jobs)
    metrics = compute_metrics(test_df["__label"].tolist(), prediction)
    class_rows = [{"feature_set": feature_set, **row} for row in classwise_metrics(test_df["__label"].tolist(), prediction)]
    result = {
        "data_version": "final_labels_v1",
        "feature_set": feature_set,
        "n_features": len(columns),
        "n_train": len(train_df),
        "n_test": len(test_df),
        **metrics,
        "Target_Macro_F1": target_macro_f1(class_rows, task),
    }
    return result, class_rows


def run_fixed(input_dir: Path, manifest_dir: Path, feature_sets: tuple[str, ...], n_estimators: int, n_jobs: int):
    manifest = pd.read_csv(manifest_dir / "fixed_split_manifest.csv", dtype={"label": str})
    metrics_rows: list[dict] = []
    class_rows: list[dict] = []
    for year in YEARS:
        for task in TASKS:
            table = read_table(input_dir, year, task)
            train_df = partition_from_manifest(table, manifest, year, task, "train", 42)
            test_df = partition_from_manifest(table, manifest, year, task, "test", 42)
            supported_sets = available_feature_sets(list(train_df.columns), list(test_df.columns), feature_sets)
            for feature_set in supported_sets:
                result, classes = evaluate_pair(train_df, test_df, feature_set, n_estimators, n_jobs, task=task)
                metrics_rows.append({
                    "experiment": "same_year_fixed",
                    "year": year,
                    "task": task,
                    **result,
                })
                class_rows.extend({"experiment": "same_year_fixed", "year": year, "task": task, **row} for row in classes)
            print(f"fixed progress {year}_{task}", flush=True)
    return pd.DataFrame(metrics_rows), pd.DataFrame(class_rows)


def run_repeated(input_dir: Path, manifest_dir: Path, feature_sets: tuple[str, ...], n_estimators: int, n_jobs: int):
    manifest = pd.read_csv(manifest_dir / "repeated_split_manifest.csv", dtype={"label": str})
    metrics_rows: list[dict] = []
    class_rows: list[dict] = []
    for year in YEARS:
        for task in TASKS:
            table = read_table(input_dir, year, task)
            for seed in REPEATED_SPLIT_SEEDS:
                train_df = partition_from_manifest(table, manifest, year, task, "train", seed)
                test_df = partition_from_manifest(table, manifest, year, task, "test", seed)
                supported_sets = available_feature_sets(list(train_df.columns), list(test_df.columns), feature_sets)
                for feature_set in supported_sets:
                    result, classes = evaluate_pair(train_df, test_df, feature_set, n_estimators, n_jobs, task=task)
                    metrics_rows.append({
                        "experiment": "same_year_repeated",
                        "year": year,
                        "task": task,
                        "split_seed": seed,
                        **result,
                    })
                    class_rows.extend({"experiment": "same_year_repeated", "year": year, "task": task, "split_seed": seed, **row} for row in classes)
            print(f"repeated progress {year}_{task}", flush=True)
    return pd.DataFrame(metrics_rows), pd.DataFrame(class_rows)


def run_cross_year(input_dir: Path, manifest_dir: Path, feature_sets: tuple[str, ...], n_estimators: int, n_jobs: int):
    manifest = pd.read_csv(manifest_dir / "fixed_split_manifest.csv", dtype={"label": str})
    tables = {(year, task): read_table(input_dir, year, task) for year in YEARS for task in TASKS}
    metrics_rows: list[dict] = []
    class_rows: list[dict] = []
    for task in TASKS:
        for train_year in YEARS:
            for test_year in YEARS:
                if train_year == test_year:
                    continue
                train_df = partition_from_manifest(tables[(train_year, task)], manifest, train_year, task, "train", 42)
                test_df = partition_from_manifest(tables[(test_year, task)], manifest, test_year, task, "test", 42)
                supported_sets = available_feature_sets(list(train_df.columns), list(test_df.columns), feature_sets)
                for feature_set in supported_sets:
                    result, classes = evaluate_pair(train_df, test_df, feature_set, n_estimators, n_jobs, task=task)
                    metrics_rows.append({
                        "experiment": "cross_year",
                        "task": task,
                        "train_year": train_year,
                        "test_year": test_year,
                        **result,
                    })
                    class_rows.extend({"experiment": "cross_year", "task": task, "train_year": train_year, "test_year": test_year, **row} for row in classes)
                print(f"cross-year progress {task} {train_year}_to_{test_year}", flush=True)
    return pd.DataFrame(metrics_rows), pd.DataFrame(class_rows)


def run_few_shot(
    input_dir: Path,
    manifest_dir: Path,
    feature_sets: tuple[str, ...],
    n_estimators: int,
    n_jobs: int,
    ratios: tuple[float, ...],
):
    manifest = pd.read_csv(manifest_dir / "fixed_split_manifest.csv", dtype={"label": str})
    metrics_rows: list[dict] = []
    class_rows: list[dict] = []
    for year in YEARS:
        for task in TASKS:
            table = read_table(input_dir, year, task)
            full_train = partition_from_manifest(table, manifest, year, task, "train", 42)
            test_df = partition_from_manifest(table, manifest, year, task, "test", 42)
            for ratio in ratios:
                for sample_seed in REPEATED_SPLIT_SEEDS:
                    train_df = few_shot_sample(full_train, ratio, sample_seed)
                    supported_sets = available_feature_sets(list(train_df.columns), list(test_df.columns), feature_sets)
                    for feature_set in supported_sets:
                        result, classes = evaluate_pair(train_df, test_df, feature_set, n_estimators, n_jobs, task=task)
                        metrics_rows.append({
                            "experiment": "few_shot",
                            "year": year,
                            "task": task,
                            "ratio": ratio,
                            "sample_seed": sample_seed,
                            **result,
                        })
                        class_rows.extend({"experiment": "few_shot", "year": year, "task": task, "ratio": ratio, "sample_seed": sample_seed, **row} for row in classes)
            print(f"few-shot progress {year}_{task}", flush=True)
    return pd.DataFrame(metrics_rows), pd.DataFrame(class_rows)


def summarize_repeated(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.groupby(["data_version", "year", "task", "feature_set"], as_index=False).agg(
        OA_mean=("OA", "mean"), OA_sd=("OA", "std"),
        Macro_F1_mean=("Macro_F1", "mean"), Macro_F1_sd=("Macro_F1", "std"),
        Target_Macro_F1_mean=("Target_Macro_F1", "mean"), Target_Macro_F1_sd=("Target_Macro_F1", "std"),
        Kappa_mean=("Kappa", "mean"), Kappa_sd=("Kappa", "std"),
        n_repeats=("split_seed", "nunique"),
    )


def compute_transfer_loss(same_year_fixed: pd.DataFrame, cross_year: pd.DataFrame) -> pd.DataFrame:
    """Transfer Loss (Eq. 2): target-year same-year score minus cross-year score."""
    same = same_year_fixed.rename(
        columns={
            "year": "test_year",
            "OA": "same_year_OA",
            "Macro_F1": "same_year_Macro_F1",
            "Target_Macro_F1": "same_year_Target_Macro_F1",
        }
    )
    cross = cross_year.rename(
        columns={
            "OA": "cross_year_OA",
            "Macro_F1": "cross_year_Macro_F1",
            "Target_Macro_F1": "cross_year_Target_Macro_F1",
        }
    )
    merged = cross.merge(
        same[["test_year", "task", "feature_set", "same_year_OA", "same_year_Macro_F1", "same_year_Target_Macro_F1"]],
        on=["test_year", "task", "feature_set"],
        how="left",
        validate="many_to_one",
    )
    merged["TL_OA"] = merged["same_year_OA"] - merged["cross_year_OA"]
    merged["TL_Macro_F1"] = merged["same_year_Macro_F1"] - merged["cross_year_Macro_F1"]
    merged["TL_Target_Macro_F1"] = merged["same_year_Target_Macro_F1"] - merged["cross_year_Target_Macro_F1"]
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fixed", "repeated", "few-shot", "cross-year", "all"), default="fixed")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--feature-sets", default=",".join(DEFAULT_FEATURE_SET_ORDER))
    parser.add_argument("--ratios", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_sets = tuple(value.strip() for value in args.feature_sets.split(",") if value.strip())
    unknown = [value for value in feature_sets if value not in FEATURE_SET_ORDER]
    if unknown:
        raise ValueError(f"Unknown feature sets: {unknown}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed: list[str] = []
    fixed_df: pd.DataFrame | None = None
    if args.stage in {"fixed", "all"}:
        fixed_df, classes = run_fixed(args.input_dir, args.manifest_dir, feature_sets, args.n_estimators, args.n_jobs)
        fixed_df.to_csv(args.output_dir / "same_year_fixed_metrics.csv", index=False)
        classes.to_csv(args.output_dir / "same_year_fixed_class_f1.csv", index=False)
        completed.extend(["same_year_fixed_metrics.csv", "same_year_fixed_class_f1.csv"])
    if args.stage in {"repeated", "all"}:
        metrics, classes = run_repeated(args.input_dir, args.manifest_dir, feature_sets, args.n_estimators, args.n_jobs)
        metrics.to_csv(args.output_dir / "same_year_repeated_metrics.csv", index=False)
        summarize_repeated(metrics).to_csv(args.output_dir / "same_year_repeated_summary.csv", index=False)
        classes.to_csv(args.output_dir / "same_year_repeated_class_f1.csv", index=False)
        completed.extend(["same_year_repeated_metrics.csv", "same_year_repeated_summary.csv", "same_year_repeated_class_f1.csv"])
    if args.stage in {"cross-year", "all"}:
        metrics, classes = run_cross_year(args.input_dir, args.manifest_dir, feature_sets, args.n_estimators, args.n_jobs)
        metrics.to_csv(args.output_dir / "cross_year_metrics.csv", index=False)
        classes.to_csv(args.output_dir / "cross_year_class_f1.csv", index=False)
        completed.extend(["cross_year_metrics.csv", "cross_year_class_f1.csv"])
        fixed_path = args.output_dir / "same_year_fixed_metrics.csv"
        if fixed_df is None and fixed_path.exists():
            fixed_df = pd.read_csv(fixed_path)
        if fixed_df is not None:
            tl = compute_transfer_loss(fixed_df, metrics)
            tl.to_csv(args.output_dir / "cross_year_transfer_loss.csv", index=False)
            completed.append("cross_year_transfer_loss.csv")
    if args.stage in {"few-shot", "all"}:
        ratios = tuple(float(value.strip()) for value in args.ratios.split(",") if value.strip())
        if not ratios or any(value <= 0 or value > 1 for value in ratios):
            raise ValueError("Few-shot ratios must be in (0, 1]")
        metrics, classes = run_few_shot(args.input_dir, args.manifest_dir, feature_sets, args.n_estimators, args.n_jobs, ratios)
        metrics.to_csv(args.output_dir / "few_shot_metrics.csv", index=False)
        classes.to_csv(args.output_dir / "few_shot_class_f1.csv", index=False)
        summary = metrics.groupby(["data_version", "year", "task", "feature_set", "ratio"], as_index=False).agg(
            OA_mean=("OA", "mean"), OA_sd=("OA", "std"),
            Macro_F1_mean=("Macro_F1", "mean"), Macro_F1_sd=("Macro_F1", "std"),
            Target_Macro_F1_mean=("Target_Macro_F1", "mean"), Target_Macro_F1_sd=("Target_Macro_F1", "std"),
            n_repeats=("sample_seed", "nunique"),
        )
        summary.to_csv(args.output_dir / "few_shot_summary.csv", index=False)
        completed.extend(["few_shot_metrics.csv", "few_shot_class_f1.csv", "few_shot_summary.csv"])
    run_log = {
        "data_version": "final_labels_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(args.input_dir.resolve()),
        "manifest_directory": str(args.manifest_dir.resolve()),
        "output_directory": str(args.output_dir.resolve()),
        "stage": args.stage,
        "feature_sets": list(feature_sets),
        "n_estimators": args.n_estimators,
        "n_jobs": args.n_jobs,
        "rf_random_state": 42,
        "zero_row_policy": "retain_rows_and_record_in_audit",
        "outputs_written": completed,
    }
    (args.output_dir / "experiment_run_log.json").write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    for filename in completed:
        print(args.output_dir / filename)


if __name__ == "__main__":
    main()
