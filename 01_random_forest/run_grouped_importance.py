"""Class-wise grouped permutation importance across five stratified 70/30 splits.

Matches Manuscript Section 2.9 & Fig. 7:
- 500-tree Random Forest (random_state=42, class_weight=None)
- Five stratified 70/30 splits (seeds 42, 100, 2023, 888, 999)
- 20 synchronous group permutations per split for each fusion pair:
  S2+GSE-V1, S2+TESSERA, S2+OLMoEarth (2023-2025), and S2+ESD (2023-2024)
- Class-wise F1 decrease averaged across permutations and splits, then normalized via Eq. (4).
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
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "01_random_forest") not in sys.path:
    sys.path.insert(0, str(ROOT / "01_random_forest"))

from run_rf_experiments import (  # noqa: E402
    DEFAULT_INPUT_DIR,
    DEFAULT_MANIFEST_DIR,
    REPEATED_SPLIT_SEEDS,
    TASKS,
    YEARS,
    feature_columns,
    feature_groups,
    partition_from_manifest,
    read_table,
)

# Official shuangchencc/ESD FSQ parameters (12 months x 6 dims = 72 continuous features)
FSQ_LEVELS = np.array([8, 8, 8, 5, 5, 5], dtype=np.int64)
FSQ_BASIS = np.cumprod(np.array([1, 8, 8, 8, 5, 5], dtype=np.int64))
FSQ_HALF_WIDTH = FSQ_LEVELS // 2

FUSION_GROUPS = {
    "S2+GSE-V1": ("S2", "GSE-V1"),
    "S2+TESSERA": ("S2", "TESSERA"),
    "S2+OLMoEarth": ("S2", "OLMoEarth"),
    "S2+ESD": ("S2", "ESD"),
}

CLASS_NAMES = {
    "Land": {1: "Cropland", 2: "Greenhouse", 3: "Orchard", 4: "Forest", 5: "Grassland", 7: "Water", 8: "Developed"},
    "X": {10: "Wheat", 11: "Barley", 12: "Garlic", 13: "Rapeseed"},
    "Q": {10: "Rice", 11: "Maize", 12: "Soybean", 13: "Other crops"},
}


def unpack_esd_official(indices: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of shuangchencc/ESD Quantizer.indices_to_codes."""
    idx = np.asarray(indices, dtype=np.int64)[..., None]
    level_indices = (idx // FSQ_BASIS) % FSQ_LEVELS
    codes = (level_indices - FSQ_HALF_WIDTH) / FSQ_HALF_WIDTH
    return codes.astype(np.float32)


def augment_with_unpacked_esd(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    unpacked_cols = [f"esd_m{m:02d}_c{c}" for m in range(1, 13) for c in range(6)]
    if all(c in table.columns for c in unpacked_cols):
        return table, unpacked_cols
    esd_raw_cols = [f"band_{m}_esd" for m in range(1, 13)]
    if not all(c in table.columns for c in esd_raw_cols):
        return table, []
    unpacked = unpack_esd_official(table[esd_raw_cols].to_numpy()).reshape(len(table), 72)
    unp_df = pd.DataFrame(unpacked, columns=unpacked_cols, index=table.index)
    return pd.concat([table, unp_df], axis=1), unpacked_cols


def run_grouped_importance(
    input_dir: Path,
    manifest_dir: Path,
    n_estimators: int,
    n_jobs: int,
    n_permutations: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(manifest_dir / "repeated_split_manifest.csv", dtype={"label": str})
    perm_rows: list[dict] = []
    rel_rows: list[dict] = []

    for year in YEARS:
        for task in TASKS:
            raw_table = read_table(input_dir, year, task)
            table, esd_unp_cols = augment_with_unpacked_esd(raw_table)
            target_labels = sorted(CLASS_NAMES[task].keys())
            s2_cols = feature_groups(list(raw_table.columns))["S2"]

            for feature_set, (_, emb_group) in FUSION_GROUPS.items():
                if emb_group == "ESD":
                    if not esd_unp_cols:
                        continue
                    emb_cols = esd_unp_cols
                    cols = s2_cols + emb_cols
                else:
                    try:
                        cols = feature_columns(list(raw_table.columns), feature_set)
                    except ValueError:
                        continue
                    emb_cols = feature_groups(list(raw_table.columns))[emb_group]

                split_perm_means: dict[tuple[int, str], list[float]] = {
                    (cl, grp): [] for cl in target_labels for grp in ("S2", emb_group)
                }
                split_perm_sds: dict[tuple[int, str], list[float]] = {
                    (cl, grp): [] for cl in target_labels for grp in ("S2", emb_group)
                }
                split_base_f1: dict[int, list[float]] = {cl: [] for cl in target_labels}
                split_test_n: dict[int, list[int]] = {cl: [] for cl in target_labels}

                n_s2 = len(s2_cols)
                group_slices = {"S2": slice(0, n_s2), emb_group: slice(n_s2, n_s2 + len(emb_cols))}

                for seed in REPEATED_SPLIT_SEEDS:
                    tr_df = partition_from_manifest(table, manifest, year, task, "train", seed)
                    te_df = partition_from_manifest(table, manifest, year, task, "test", seed)
                    X_tr = tr_df[cols].to_numpy(dtype=np.float32)
                    y_tr = tr_df["__label"].to_numpy()
                    X_te = te_df[cols].to_numpy(dtype=np.float32)
                    y_te = te_df["__label"].to_numpy()

                    clf = RandomForestClassifier(
                        n_estimators=n_estimators,
                        random_state=42,
                        n_jobs=n_jobs,
                        class_weight=None,
                    )
                    clf.fit(X_tr, y_tr)

                    all_lbls = sorted(set(y_te.tolist()), key=lambda v: int(v))
                    base_f1_arr = f1_score(y_te, clf.predict(X_te), labels=all_lbls, average=None, zero_division=0)
                    base_map = {int(l): float(v) for l, v in zip(all_lbls, base_f1_arr)}
                    for cl in target_labels:
                        split_base_f1[cl].append(base_map[cl])
                        split_test_n[cl].append(int((y_te == str(cl)).sum()))

                    for grp_idx, (grp_name, slc) in enumerate(group_slices.items()):
                        esd_rng = (
                            np.random.default_rng(seed * 1000 + grp_idx * 100 + int(year))
                            if emb_group == "ESD"
                            else None
                        )
                        per_cl_dec: dict[int, list[float]] = {cl: [] for cl in target_labels}
                        for rep_i in range(1, n_permutations + 1):
                            if esd_rng is not None:
                                rng = esd_rng
                            else:
                                # Exact seed rule from the archived five-split non-ESD runs
                                split_offset = 0 if seed == 42 else seed * 1_000_000
                                rng = np.random.default_rng(
                                    split_offset + 42000 + int(year) * 100 + grp_idx * 10 + (rep_i - 1)
                                )
                            X_perm = X_te.copy()
                            perm_idx = rng.permutation(len(X_te))
                            X_perm[:, slc] = X_perm[perm_idx, slc]
                            p_f1_arr = f1_score(
                                y_te, clf.predict(X_perm), labels=all_lbls, average=None, zero_division=0
                            )
                            p_map = {int(l): float(v) for l, v in zip(all_lbls, p_f1_arr)}
                            for cl in target_labels:
                                dec = base_map[cl] - p_map[cl]
                                per_cl_dec[cl].append(dec)
                                perm_rows.append(
                                    {
                                        "year": int(year),
                                        "task": task,
                                        "feature_set": feature_set,
                                        "split_seed": seed,
                                        "class_label": cl,
                                        "permuted_group": grp_name,
                                        "permutation_repeat": rep_i,
                                        "F1_decrease": dec,
                                    }
                                )
                        for cl in target_labels:
                            split_perm_means[(cl, grp_name)].append(float(np.mean(per_cl_dec[cl])))
                            split_perm_sds[(cl, grp_name)].append(
                                float(np.std(per_cl_dec[cl], ddof=1)) if len(per_cl_dec[cl]) > 1 else 0.0
                            )

                for cl in target_labels:
                    m_s2 = float(np.mean(split_perm_means[(cl, "S2")]))
                    m_emb = float(np.mean(split_perm_means[(cl, emb_group)]))
                    pos_s2 = max(m_s2, 0.0)
                    pos_emb = max(m_emb, 0.0)
                    pos_sum = pos_s2 + pos_emb
                    status = "normalized" if pos_sum > 0 else "undefined_nonpositive_sum"
                    for grp_name, m_val, pos_val in [("S2", m_s2, pos_s2), (emb_group, m_emb, pos_emb)]:
                        sd_val = float(np.std(split_perm_means[(cl, grp_name)], ddof=1))
                        rel_rows.append(
                            {
                                "year": int(year),
                                "task": task,
                                "feature_set": feature_set,
                                "class_label": cl,
                                "class_name": CLASS_NAMES[task][cl],
                                "permuted_group": grp_name,
                                "importance_mean": m_val,
                                "importance_sd": sd_val,
                                "mean_within_split_permutation_sd": float(np.mean(split_perm_sds[(cl, grp_name)])),
                                "baseline_class_F1": float(np.mean(split_base_f1[cl])),
                                "baseline_class_F1_sd": float(np.std(split_base_f1[cl], ddof=1)),
                                "n_test_class_min": int(min(split_test_n[cl])),
                                "n_test_class_max": int(max(split_test_n[cl])),
                                "n_splits": len(REPEATED_SPLIT_SEEDS),
                                "n_permutations_per_split": n_permutations,
                                "mean_F1_decrease_pp": m_val * 100.0,
                                "SD_across_splits_pp": sd_val * 100.0,
                                "mean_baseline_F1_percent": float(np.mean(split_base_f1[cl])) * 100.0,
                                "positive_mean_importance": pos_val,
                                "positive_importance_sum": pos_sum,
                                "relative_importance_percent": (pos_val / pos_sum * 100.0) if pos_sum > 0 else np.nan,
                                "normalization_status": status,
                            }
                        )
            print(f"importance progress {year}_{task}", flush=True)

    return pd.DataFrame(perm_rows), pd.DataFrame(rel_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "grouped_importance")
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-permutations", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    perm_df, rel_df = run_grouped_importance(
        args.input_dir, args.manifest_dir, args.n_estimators, args.n_jobs, args.n_permutations
    )
    perm_df.to_csv(args.output_dir / "classwise_grouped_importance_permutations.csv", index=False)
    rel_df.to_csv(args.output_dir / "classwise_relative_group_importance_five_splits.csv", index=False)
    run_log = {
        "data_version": "final_labels_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(args.input_dir.resolve()),
        "manifest_directory": str(args.manifest_dir.resolve()),
        "output_directory": str(args.output_dir.resolve()),
        "feature_sets": list(FUSION_GROUPS),
        "n_estimators": args.n_estimators,
        "rf_random_state": 42,
        "split_seeds": list(REPEATED_SPLIT_SEEDS),
        "n_permutations_per_split": args.n_permutations,
        "esd_encoding": "72-d FSQ unpacked (12 months x 6 dims)",
    }
    (args.output_dir / "importance_run_log.json").write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
