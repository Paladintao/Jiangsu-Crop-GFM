"""Train 500-tree RF across two-tier spatial validation protocols:
  - Tier 1: 5 origin-shifted 5 km buffered spatial block replicates (B5_rep0..4)
            and sample-count-matched random controls (Matched_rep0..4)
  - Tier 2: Three-region leave-one-region-out (LORO) across Southern, Central,
            and Northern Jiangsu.

- Coordinates and partition fields are strictly excluded from all predictors.
- Caches each fold prediction with a full SHA-256 signature.
"""

from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "01_random_forest") not in sys.path:
    sys.path.insert(0, str(ROOT / "01_random_forest"))

import run_rf_experiments as rf  # noqa: E402
from run_rf_experiments import augment_with_unpacked_esd, get_s2_cols_rf  # noqa: E402

OUT = ROOT / "outputs" / "spatial_validation"
INPUT_DIR = ROOT / "data" / "complete_case"
MANIFEST_DIR = ROOT / "data" / "manifests"
IDX = ROOT / "data" / "spatial_index"
P = OUT / "private"

REGION_FOLD_MAP = {"苏南": 1, "苏中": 2, "苏北": 3}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preload_tables(base_idx: pd.DataFrame) -> dict[tuple[int, str], tuple]:
    protocol_path = MANIFEST_DIR / "data_protocol.json"
    hashes = (
        {it["file"]: it["sha256"] for it in json.loads(protocol_path.read_text(encoding="utf-8"))["source_files"]}
        if protocol_path.exists()
        else {}
    )
    tables = {}
    for (y, t), b in base_idx.groupby(["year", "task"], sort=False):
        b = b.sort_values("row_index")
        file = INPUT_DIR / b.source_file.iloc[0]
        fhash = sha(file)
        if file.name in hashes:
            assert fhash == hashes[file.name]
        tab = rf.read_table(file.parent, str(y), t)
        labels = tab["__label"].to_numpy(dtype=str)
        assert (b.row_index.to_numpy() == np.arange(len(tab))).all()
        assert np.array_equal(labels, b.label.to_numpy(dtype=str))
        configs = rf.available_feature_sets(list(tab), list(tab))
        assert len(configs) == (8 if y == 2025 else 10)
        esd_cols: list[str] = []
        if y != 2025:
            tab, esd_cols = augment_with_unpacked_esd(tab)
            assert len(esd_cols) == 72, f"Expected 72 unpacked ESD cols, got {len(esd_cols)}"
        xs = {}
        for name in configs:
            if "ESD" in name:
                s2_cols = get_s2_cols_rf(list(tab)) if "+" in name else []
                cols = s2_cols + esd_cols
                if name == "ESD":
                    assert len(cols) == 72
                else:
                    assert len(cols) == len(s2_cols) + 72
            else:
                cols = rf.feature_columns(list(tab), name)
            assert len(set(cols)) == len(cols) and not (set(cols) & {"MCID", "landid", "__row_index", "__label"})
            arr = np.ascontiguousarray(tab[cols], dtype=np.float32)
            assert np.isfinite(arr).all()
            xs[name] = arr
        tables[(y, t)] = (fhash, labels, configs, xs)
    return tables


def run_tag(
    tag: str,
    idx: pd.DataFrame,
    tables: dict[tuple[int, str], tuple],
    workers: int,
    jobs: int,
    v1_dir: Path | None = None,
) -> tuple[int, int]:
    save = P / tag
    save.mkdir(parents=True, exist_ok=True)
    idx.to_csv(P / f"{tag}_used.csv", index=False, encoding="utf-8-sig")

    rep_reused = 0
    rep_fitted = 0
    t_rep = time.perf_counter()

    for (y, t), b in idx.groupby(["year", "task"], sort=False):
        b = b.sort_values("row_index")
        fhash, labels, configs, xs = tables[(y, t)]

        def fit_one(item: tuple[str, int]) -> str:
            n, f = item
            x = xs[n]
            tr = np.flatnonzero(b[f"train{f}"].to_numpy())
            te = np.flatnonzero(b["fold"].to_numpy() == f)
            assert len(tr) and len(te) and not np.intersect1d(tr, te).size
            fname = f"{y}_{t}_{n.replace('/', '-')}_{f}.npz"
            dest = save / fname
            sig = hashlib.sha256(
                (fhash + n + sklearn.__version__ + "RF500_42").encode()
                + tr.tobytes()
                + te.tobytes()
                + x.tobytes()
            ).hexdigest()
            if dest.exists():
                with np.load(dest) as old:
                    if old["sig"].item() == sig:
                        return "cached"
            if v1_dir is not None and (v1_dir / fname).exists():
                with np.load(v1_dir / fname) as old:
                    if old["sig"].item() == sig:
                        tmp = dest.with_suffix(".part.npz")
                        np.savez_compressed(tmp, **{k: old[k] for k in old.files})
                        tmp.replace(dest)
                        return "reused_v1"
            model = RandomForestClassifier(
                n_estimators=500, random_state=42, n_jobs=jobs, class_weight=None
            )
            model.fit(x[tr], labels[tr])
            pred = model.predict(x[te]).astype(int)
            tmp = dest.with_suffix(".part.npz")
            np.savez_compressed(
                tmp, i=te, pred=pred, f=f, n=n, y=y, t=t, sig=sig, n_train=len(tr), p=x.shape[1]
            )
            tmp.replace(dest)
            return "fitted"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            statuses = list(pool.map(fit_one, [(n, f) for n in configs for f in (1, 2, 3)]))
        rep_reused += sum(s in {"cached", "reused_v1"} for s in statuses)
        rep_fitted += sum(s == "fitted" for s in statuses)

    print(
        f"{tag}: total={len(list(save.glob('*.npz')))} "
        f"(reused={rep_reused}, fitted={rep_fitted}) in {time.perf_counter() - t_rep:.1f}s",
        flush=True,
    )
    return rep_reused, rep_fitted


def run_all(protocols: tuple[str, ...] = ("B5", "Matched", "LORO"), workers: int = 16, jobs: int = 1) -> None:
    t0 = time.perf_counter()
    P.mkdir(parents=True, exist_ok=True)
    base_idx = pd.read_csv(IDX / "region_index.csv")
    assert len(base_idx) == 35140

    tables = preload_tables(base_idx)
    print(f"Preloaded 9 tables (72-dim ESD verified) in {time.perf_counter() - t0:.1f}s", flush=True)

    reused_total = 0
    fitted_total = 0

    for proto in protocols:
        if proto == "LORO":
            idx = base_idx.copy()
            idx["fold"] = idx["region"].map(REGION_FOLD_MAP)
            for f_idx in (1, 2, 3):
                idx[f"train{f_idx}"] = idx["fold"].ne(f_idx)
            assert len(idx) == 35140 and idx["fold"].notna().all()
            r, f = run_tag("LORO", idx, tables, workers, jobs)
            reused_total += r
            fitted_total += f
        else:
            for rep in range(5):
                tag = f"{proto}_rep{rep}"
                folds = pd.read_csv(P / f"{tag}_manifest.csv")
                idx = base_idx.merge(folds, on=["year", "task", "row_index", "label"], validate="1:1")
                assert len(idx) == 35140 and idx["fold"].notna().all()
                r, f = run_tag(tag, idx, tables, workers, jobs)
                reused_total += r
                fitted_total += f

    print(
        f"ALL DONE: reused={reused_total}, fitted={fitted_total}, "
        f"total_elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", nargs="+", default=["B5", "Matched", "LORO"], choices=("B5", "Matched", "LORO"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run_all(tuple(args.protocols), args.workers, args.jobs)


if __name__ == "__main__":
    main()
