"""Score three-region leave-one-region-out (LORO) predictions with an explicit
per-fold training support threshold (train_n >= 20) and generate class-coverage
audits and summary tables (Supplementary Table S7).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "spatial_validation"
S = OUT / "summary"

MIN_TRAIN_N = 20
REGIONS = ["苏南", "苏中", "苏北"]
REGION_EN = {"苏南": "Southern Jiangsu", "苏中": "Central Jiangsu", "苏北": "Northern Jiangsu"}

CLASS_EN = {
    ("Land", 1): "Cropland",
    ("Land", 2): "Greenhouse",
    ("Land", 3): "Orchard",
    ("Land", 4): "Forest",
    ("Land", 5): "Grassland",
    ("Land", 7): "Water",
    ("Land", 8): "Developed",
    ("X", 10): "Wheat",
    ("X", 11): "Barley",
    ("X", 12): "Garlic",
    ("X", 13): "Rapeseed",
    ("Q", 10): "Rice",
    ("Q", 11): "Maize",
    ("Q", 12): "Soybean",
    ("Q", 13): "Other crops",
}

FEATURE_ORDER = [
    "S2", "S1+S2+L8/9",
    "GSE-V1", "TESSERA", "OLMoEarth", "ESD",
    "S2+GSE-V1", "S2+TESSERA", "S2+OLMoEarth", "S2+ESD",
]


def run() -> None:
    S.mkdir(parents=True, exist_ok=True)
    loro_base = OUT / "private"
    used = pd.read_csv(loro_base / "LORO_used.csv")
    assert len(used) == 35140

    # Verify all 252 LORO npz predictions and check ESD p==72
    lookup = {}
    for f in (loro_base / "LORO").glob("*.npz"):
        with np.load(f) as d:
            key = (int(d["y"]), str(d["t"]), str(d["n"]), int(d["f"]))
            lookup[key] = {k: d[k] for k in d.files}
            if key[2] == "ESD":
                assert int(d["p"]) == 72, f"Expected 72-dim ESD in LORO, got {int(d['p'])}"
    assert len(lookup) == 252

    # 1. Build per-(year, task, label) LORO support audit across all 3 regional folds
    support_rows = []
    for (year, task), b in used.groupby(["year", "task"], sort=True):
        b = b.sort_values("row_index")
        truth = b["label"].to_numpy()
        labels = np.unique(truth)
        target_labels = labels if task == "Land" else np.arange(10, 14)

        for lbl in target_labels:
            counts = {}
            train_counts = {}
            for f_idx, reg in enumerate(REGIONS, start=1):
                te = b["fold"].to_numpy() == f_idx
                tr = b[f"train{f_idx}"].to_numpy()
                counts[reg] = int((truth[te] == lbl).sum())
                train_counts[reg] = int((truth[tr] == lbl).sum())

            # A fold needs train_n >= MIN_TRAIN_N whenever test_n > 0 (and overall min_train across folds with test_n > 0)
            active_train = [train_counts[r] for r in REGIONS if counts[r] > 0]
            min_tr_active = min(active_train) if active_train else 0
            min_tr_all = min(train_counts.values())
            n_regions_present = sum(v > 0 for v in counts.values())
            eligible = (min_tr_active >= MIN_TRAIN_N) and (n_regions_present >= 2)

            if min_tr_active == 0:
                status = "Zero-shot (single-region only)"
            elif min_tr_active < MIN_TRAIN_N:
                status = f"Sparse training (min train_n={min_tr_active} < {MIN_TRAIN_N})"
            else:
                status = f"Eligible (min train_n={min_tr_active} >= {MIN_TRAIN_N})"

            support_rows.append(
                dict(
                    year=int(year), task=task, label=int(lbl),
                    class_en=CLASS_EN[(task, int(lbl))],
                    n_south=counts["苏南"], n_central=counts["苏中"], n_north=counts["苏北"],
                    total_n=sum(counts.values()),
                    train_if_hold_south=train_counts["苏南"],
                    train_if_hold_central=train_counts["苏中"],
                    train_if_hold_north=train_counts["苏北"],
                    min_train_active=min_tr_active,
                    min_train_all_folds=min_tr_all,
                    n_regions_present=n_regions_present,
                    eligible_ge20=eligible,
                    status=status,
                )
            )

    sup_df = pd.DataFrame(support_rows)
    sup_df.to_csv(S / "loro_class_eligibility_audit.csv", index=False, encoding="utf-8-sig")

    # 2. Compute pooled out-of-fold per-class F1 and OA for every (year, task, feature_set)
    #    preserving full multi-class confusion matrices (errors with non-target classes included).
    pooled_class_rows = []
    pooled_task_rows = []

    elig_map = {
        (r.year, r.task, r.label): bool(r.eligible_ge20)
        for r in sup_df.itertuples()
    }

    for (year, task), b in used.groupby(["year", "task"], sort=True):
        b = b.sort_values("row_index")
        truth = b["label"].to_numpy()
        labels = np.unique(truth)
        target_labels = labels if task == "Land" else np.arange(10, 14)

        configs = [c for c in FEATURE_ORDER if not (year == 2025 and "ESD" in c)]
        for feat in configs:
            pred = np.full(len(b), -1, dtype=int)
            for f_idx in (1, 2, 3):
                r = lookup[(int(year), task, feat, f_idx)]
                te = b["fold"].to_numpy() == f_idx
                assert np.array_equal(r["i"], np.flatnonzero(te))
                pred[te] = r["pred"]
            assert (pred >= 0).all()

            cm = confusion_matrix(truth, pred, labels=labels)
            oa = float(np.trace(cm) / cm.sum())
            f1_all = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
            f1_map = {int(l): float(v) for l, v in zip(labels, f1_all)}

            target_f1_all = float(np.mean([f1_map[int(l)] for l in target_labels]))
            elig_labels = [int(l) for l in target_labels if elig_map[(int(year), task, int(l))]]
            elig_f1 = float(np.mean([f1_map[l] for l in elig_labels])) if elig_labels else np.nan

            pooled_task_rows.append(
                dict(
                    year=int(year), task=task, feature_set=feat,
                    OA=oa,
                    target_F1_all=target_f1_all,
                    eligible_F1_ge20=elig_f1,
                    n_eligible_classes=len(elig_labels),
                    eligible_classes=", ".join(CLASS_EN[(task, l)] for l in elig_labels),
                )
            )
            for l in target_labels:
                l_int = int(l)
                pooled_class_rows.append(
                    dict(
                        year=int(year), task=task, feature_set=feat,
                        label=l_int, class_en=CLASS_EN[(task, l_int)],
                        eligible_ge20=elig_map[(int(year), task, l_int)],
                        F1=f1_map[l_int],
                    )
                )

    pt_df = pd.DataFrame(pooled_task_rows)
    pc_df = pd.DataFrame(pooled_class_rows)
    pt_df.to_csv(S / "loro_annual_thresholded.csv", index=False, encoding="utf-8-sig")
    pc_df.to_csv(S / "loro_class_f1_thresholded.csv", index=False, encoding="utf-8-sig")

    # 3. Summarize eligible per-crop LORO F1 across eligible years (equal year weight)
    elig_pc = pc_df[pc_df["eligible_ge20"]].copy()
    crop_sum = (
        elig_pc.groupby(["task", "label", "class_en", "feature_set"])
        .agg(
            F1_mean=("F1", "mean"),
            F1_sd=("F1", "std"),
            years_n=("year", "nunique"),
            years_list=("year", lambda v: ",".join(str(x) for x in sorted(v.unique()))),
        )
        .reset_index()
    )
    crop_sum.to_csv(S / "loro_eligible_class_summary.csv", index=False, encoding="utf-8-sig")

    # Also summarize Land Use across all seven land-use classes (matching Note S2 & Fig. S4G)
    land_sum = (
        pt_df[pt_df["task"] == "Land"]
        .groupby("feature_set")
        .agg(
            OA=("OA", "mean"),
            F1_all7=("target_F1_all", "mean"),
            years=("year", "nunique"),
        )
        .reindex(FEATURE_ORDER)
        .reset_index()
    )
    land_sum.to_csv(S / "loro_land_summary.csv", index=False, encoding="utf-8-sig")

    # Print concise audit summary
    print("=== LORO Class Eligibility Audit (train_n >= 20 on active folds) ===")
    print(sup_df[sup_df["task"] != "Land"][["year", "task", "class_en", "n_south", "n_central", "n_north", "min_train_active", "status"]].to_string(index=False))
    print("\n=== LORO Eligible Seasonal Crop F1 (%, mean over eligible years) ===")
    piv = crop_sum[crop_sum["task"] != "Land"].pivot(index="feature_set", columns=["task", "class_en", "years_list"], values="F1_mean").reindex(FEATURE_ORDER) * 100
    print(piv.round(2).to_string())
    print("\n=== LORO Land Use Summary (7-class, %) ===")
    ls = land_sum.copy()
    for c in ("OA", "F1_all7"):
        ls[c] = (ls[c] * 100).round(2)
    print(ls.to_string(index=False))


if __name__ == "__main__":
    run()
