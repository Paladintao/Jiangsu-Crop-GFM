"""Score all 5 origin-shifted 5 km buffered spatial block (B5) and matched random
control replicates, producing mean ± SD summary tables alongside Random 70/30
reference scores (Supplementary Table S6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "spatial_validation"
RF_RESULTS_DIR = ROOT / "outputs" / "rf_results"
P = OUT / "private"
S = OUT / "summary"

FEATURE_ORDER = [
    "S2", "S1+S2+L8/9",
    "GSE-V1", "TESSERA", "OLMoEarth", "ESD",
    "S2+GSE-V1", "S2+TESSERA", "S2+OLMoEarth", "S2+ESD",
]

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


def load_random70_ref(rf_results_dir: Path = RF_RESULTS_DIR) -> pd.DataFrame:
    """Load 5-seed stratified 70/30 reference from `01_random_forest/run_rf_experiments.py` outputs."""
    d = pd.read_csv(rf_results_dir / "same_year_repeated_metrics.csv")
    c = pd.read_csv(rf_results_dir / "same_year_repeated_class_f1.csv")
    keys = ["year", "task", "feature_set", "split_seed"]
    assert len(d) == 420
    c_t = c[(c["task"] == "Land") | (c["class_label"] >= 10)]
    tf1 = c_t.groupby(keys)["F1"].mean().rename("target_F1").reset_index()
    d = d.merge(tf1, on=keys, validate="1:1")
    # Average across years within each (task, feature_set, split_seed), then mean & SD across 5 seeds
    by_seed = d.groupby(["task", "feature_set", "split_seed"])[["OA", "target_F1"]].mean().reset_index()
    summary = (
        by_seed.groupby(["task", "feature_set"])
        .agg(
            Random70_OA_mean=("OA", "mean"),
            Random70_OA_sd=("OA", "std"),
            Random70_F1_mean=("target_F1", "mean"),
            Random70_F1_sd=("target_F1", "std"),
        )
        .reset_index()
    )
    return summary


def score_protocol_rep(proto: str, rep: int) -> tuple[list[dict], list[dict]]:
    tag = f"{proto}_rep{rep}"
    used = pd.read_csv(P / f"{tag}_used.csv")
    assert len(used) == 35140 and not used.duplicated(["year", "task", "row_index"]).any()

    lookup = {}
    for f in (P / tag).glob("*.npz"):
        with np.load(f) as d:
            key = (int(d["y"]), str(d["t"]), str(d["n"]), int(d["f"]))
            assert key not in lookup
            lookup[key] = {k: d[k] for k in d.files}
            if key[2] == "ESD":
                assert int(d["p"]) == 72, f"{tag} {key} has p={int(d['p'])}, expected 72"
    assert len(lookup) == 252, f"{tag} expected 252 npz, found {len(lookup)}"

    annual_rows = []
    class_rows = []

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
                tr = b[f"train{f_idx}"].to_numpy()
                assert np.array_equal(r["i"], np.flatnonzero(te))
                assert int(r["n_train"]) == int(tr.sum())
                assert not (te & tr).any()
                assert (pred[te] == -1).all()
                pred[te] = r["pred"]
            assert (pred >= 0).all()

            cm = confusion_matrix(truth, pred, labels=labels)
            oa = float(np.trace(cm) / cm.sum())
            f1_vec = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
            f1_map = {int(l): float(v) for l, v in zip(labels, f1_vec)}
            target_f1 = float(np.mean([f1_map[int(l)] for l in target_labels]))

            annual_rows.append(
                dict(
                    protocol=proto, rep=rep, year=int(year), task=task,
                    feature_set=feat, n_test=len(truth), OA=oa, target_F1=target_f1,
                )
            )
            for l in target_labels:
                li = int(l)
                class_rows.append(
                    dict(
                        protocol=proto, rep=rep, year=int(year), task=task,
                        feature_set=feat, label=li, class_en=CLASS_EN[(task, li)],
                        F1=f1_map[li],
                    )
                )

    return annual_rows, class_rows


def run() -> None:
    S.mkdir(parents=True, exist_ok=True)
    all_annual = []
    all_class = []
    for proto in ("B5", "Matched"):
        for rep in range(5):
            a, c = score_protocol_rep(proto, rep)
            all_annual.extend(a)
            all_class.extend(c)

    ann = pd.DataFrame(all_annual)
    cls = pd.DataFrame(all_class)
    assert len(ann) == 84 * 5 * 2  # 84 year-task-config x 5 reps x 2 protocols = 840
    ann.to_csv(S / "shifted5_rep_annual.csv", index=False, encoding="utf-8-sig")
    cls.to_csv(S / "shifted5_rep_class_f1.csv", index=False, encoding="utf-8-sig")

    # 1. Equal-year averages per (protocol, rep, task, feature_set)
    by_rep = ann.groupby(["protocol", "rep", "task", "feature_set"]).agg(
        OA=("OA", "mean"), target_F1=("target_F1", "mean"), years=("year", "nunique")
    ).reset_index()

    # Paired B5 - Matched within each (rep, task, feature_set)
    b5_r = by_rep[by_rep["protocol"] == "B5"].set_index(["rep", "task", "feature_set"])
    m_r = by_rep[by_rep["protocol"] == "Matched"].set_index(["rep", "task", "feature_set"])
    diff_r = pd.DataFrame({
        "B5_OA": b5_r["OA"],
        "Matched_OA": m_r["OA"],
        "OA_B5_minus_Matched_pp": 100.0 * (b5_r["OA"] - m_r["OA"]),
        "B5_F1": b5_r["target_F1"],
        "Matched_F1": m_r["target_F1"],
        "F1_B5_minus_Matched_pp": 100.0 * (b5_r["target_F1"] - m_r["target_F1"]),
        "years": b5_r["years"],
    }).reset_index()

    task_sum = (
        diff_r.groupby(["task", "feature_set"])
        .agg(
            years=("years", "first"),
            Matched_OA_mean=("Matched_OA", "mean"),
            Matched_OA_sd=("Matched_OA", "std"),
            B5_OA_mean=("B5_OA", "mean"),
            B5_OA_sd=("B5_OA", "std"),
            OA_drop_pp_mean=("OA_B5_minus_Matched_pp", "mean"),
            OA_drop_pp_sd=("OA_B5_minus_Matched_pp", "std"),
            Matched_F1_mean=("Matched_F1", "mean"),
            Matched_F1_sd=("Matched_F1", "std"),
            B5_F1_mean=("B5_F1", "mean"),
            B5_F1_sd=("B5_F1", "std"),
            F1_drop_pp_mean=("F1_B5_minus_Matched_pp", "mean"),
            F1_drop_pp_sd=("F1_B5_minus_Matched_pp", "std"),
        )
        .reset_index()
    )
    r70 = load_random70_ref()
    task_sum = task_sum.merge(r70, on=["task", "feature_set"], validate="1:1")
    task_sum["task_ord"] = task_sum["task"].map({"Land": 0, "X": 1, "Q": 2})
    task_sum["feat_ord"] = task_sum["feature_set"].map({f: i for i, f in enumerate(FEATURE_ORDER)})
    task_sum = task_sum.sort_values(["task_ord", "feat_ord"]).drop(columns=["task_ord", "feat_ord"])
    task_sum.to_csv(S / "shifted5_task_summary.csv", index=False, encoding="utf-8-sig")

    # 2. Paired gains vs S2 (standalone) and vs S1+S2+L8/9 (fusion) across the 9 (or 6 for ESD) year-task pairs
    # First average across 5 replicates within each (protocol, year, task, feature_set)
    yt_mean = ann.groupby(["protocol", "year", "task", "feature_set"])[["OA", "target_F1"]].mean().reset_index()
    yt_mean.to_csv(S / "shifted5_year_task_means.csv", index=False, encoding="utf-8-sig")

    kk = ["protocol", "year", "task"]
    for base_name, tag in [("S2", "s2"), ("S1+S2+L8/9", "multi")]:
        b_df = yt_mean[yt_mean["feature_set"] == base_name][kk + ["OA", "target_F1"]].rename(
            columns={"OA": "b_oa", "target_F1": "b_f1"}
        )
        yt_mean = yt_mean.merge(b_df, on=kk, validate="m:1")
        yt_mean[f"OA_vs_{tag}_pp"] = 100.0 * (yt_mean["OA"] - yt_mean.pop("b_oa"))
        yt_mean[f"F1_vs_{tag}_pp"] = 100.0 * (yt_mean["target_F1"] - yt_mean.pop("b_f1"))

    g_df = yt_mean[~yt_mean["feature_set"].isin(["S2", "S1+S2+L8/9"])].copy()
    g_df["baseline"] = np.where(g_df["feature_set"].str.startswith("S2+"), "S1+S2+L8/9", "S2")
    g_df["OA_gain_pp"] = np.where(g_df["baseline"] == "S2", g_df["OA_vs_s2_pp"], g_df["OA_vs_multi_pp"])
    g_df["F1_gain_pp"] = np.where(g_df["baseline"] == "S2", g_df["F1_vs_s2_pp"], g_df["F1_vs_multi_pp"])

    paired_overall = (
        g_df.groupby(["protocol", "feature_set", "baseline"])
        .agg(
            pairs=("year", "size"),
            OA_gain_pp=("OA_gain_pp", "mean"),
            F1_gain_pp=("F1_gain_pp", "mean"),
            positive_OA=("OA_gain_pp", lambda v: int((v > 1e-9).sum())),
            positive_F1=("F1_gain_pp", lambda v: int((v > 1e-9).sum())),
        )
        .reset_index()
    )
    paired_overall["feat_ord"] = paired_overall["feature_set"].map({f: i for i, f in enumerate(FEATURE_ORDER)})
    paired_overall = paired_overall.sort_values(["protocol", "feat_ord"]).drop(columns=["feat_ord"])
    paired_overall.to_csv(S / "shifted5_paired_gains.csv", index=False, encoding="utf-8-sig")

    paired_by_task = (
        g_df.groupby(["protocol", "task", "feature_set", "baseline"])
        .agg(
            pairs=("year", "size"),
            OA_gain_pp=("OA_gain_pp", "mean"),
            F1_gain_pp=("F1_gain_pp", "mean"),
            positive_OA=("OA_gain_pp", lambda v: int((v > 1e-9).sum())),
            positive_F1=("F1_gain_pp", lambda v: int((v > 1e-9).sum())),
        )
        .reset_index()
    )
    paired_by_task.to_csv(S / "shifted5_paired_gains_by_task.csv", index=False, encoding="utf-8-sig")

    # 3. Per-class F1 summary across 5 replicates (equal-year mean per rep, then mean & SD across 5 reps)
    cls_rep = cls.groupby(["protocol", "rep", "task", "label", "class_en", "feature_set"])["F1"].mean().reset_index()
    cls_sum = (
        cls_rep.groupby(["protocol", "task", "label", "class_en", "feature_set"])
        .agg(F1_mean=("F1", "mean"), F1_sd=("F1", "std"))
        .reset_index()
    )
    cls_sum.to_csv(S / "shifted5_class_summary.csv", index=False, encoding="utf-8-sig")

    print("=== Shifted-5 B5 vs Matched Task Summary (key rows, %) ===")
    disp = task_sum.copy()
    for c in ["Matched_OA_mean", "Matched_OA_sd", "B5_OA_mean", "B5_OA_sd", "Matched_F1_mean", "Matched_F1_sd", "B5_F1_mean", "B5_F1_sd"]:
        disp[c] = (disp[c] * 100).round(2)
    for c in ["OA_drop_pp_mean", "F1_drop_pp_mean"]:
        disp[c] = disp[c].round(2)
    print(disp[["task", "feature_set", "Matched_OA_mean", "B5_OA_mean", "B5_OA_sd", "Matched_F1_mean", "B5_F1_mean", "B5_F1_sd", "F1_drop_pp_mean"]].to_string(index=False))
    print("\n=== Shifted-5 Paired Gains (B5) ===")
    print(paired_overall[paired_overall["protocol"] == "B5"].round(2).to_string(index=False))


if __name__ == "__main__":
    run()
