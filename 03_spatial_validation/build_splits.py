"""Build 5 shifted-origin 5 km buffered spatial block splits (B5_rep0..4) and
matched random controls (Matched_rep0..4) in an isolated versioned directory.

Does NOT modify any existing inputs, manifests, or previous output directories.
All row-level manifests stay strictly under `private/` (never exported).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "spatial_validation"
IDX = ROOT / "data" / "spatial_index"
P = OUT / "private"
S = OUT / "summary"

WIDTH_M = 5000.0
BUFFER_M = 1000.0

# 5 Latin-hypercube-spaced origin shifts within [0, 5000) x [0, 5000) m
# Paired with the project's canonical 5 seeds. rep 0 = (0, 0), seed 42 matches v1.
REPLICATES = [
    {"rep": 0, "seed": 42, "dx_m": 0, "dy_m": 0},
    {"rep": 1, "seed": 100, "dx_m": 1000, "dy_m": 2000},
    {"rep": 2, "seed": 2023, "dx_m": 2000, "dy_m": 4000},
    {"rep": 3, "seed": 888, "dx_m": 3000, "dy_m": 1000},
    {"rep": 4, "seed": 999, "dx_m": 4000, "dy_m": 3000},
]


def build_groups(row: np.ndarray, xy: np.ndarray, dx: float, dy: float, n: int) -> tuple[np.ndarray, int]:
    shifted = np.column_stack([xy[:, 0] - dx, xy[:, 1] - dy])
    cells, ci = np.unique(np.floor(shifted / WIDTH_M).astype(int), axis=0, return_inverse=True)
    par = list(range(len(cells)))

    def find(a: int) -> int:
        while a != par[a]:
            par[a] = par[par[a]]
            a = par[a]
        return a

    assigned = np.full(n, -1)
    for i, c in zip(row, ci):
        if assigned[i] >= 0:
            par[find(c)] = find(assigned[i])
        assigned[i] = c
    assert (assigned >= 0).all()
    g = np.unique([find(c) for c in assigned], return_inverse=True)[1]
    assert np.unique(np.column_stack([ci, g[row]]), axis=0).shape[0] == len(cells)
    return g, len(cells)


def choose_folds(y: np.ndarray, g: np.ndarray, seed: int) -> np.ndarray:
    """Select balanced 3-fold assignment of whole groups over 4,096 random candidates."""
    _, j = np.unique(y, return_inverse=True)
    n_groups = g.max() + 1
    a = np.zeros((n_groups, j.max() + 1))
    np.add.at(a, (g, j), 1)
    rng = np.random.default_rng(seed)
    best = np.inf
    win = None
    col_sums = a.sum(0)
    for _ in range(16):
        F = rng.integers(0, 3, (256, n_groups), dtype=np.int8)
        c = np.stack([(F == i).astype(float) @ a for i in range(3)], axis=1)
        share = c.sum(axis=2) / len(y)
        score = (
            1000 * (c == col_sums).sum(axis=(1, 2))
            + 10 * (c == 0).sum(axis=(1, 2))
            + 10 * np.square(share - 1.0 / 3.0).sum(1)
            + np.square(c / col_sums - 1.0 / 3.0).mean((1, 2))
        )
        z = int(score.argmin())
        if score[z] < best:
            best = float(score[z])
            win = F[z].copy()
    assert win is not None
    return win[g] + 1


def nearest_dist(row: np.ndarray, xy: np.ndarray, sel: np.ndarray, n: int) -> np.ndarray:
    dist = cKDTree(xy[sel[row]]).query(xy, k=1)[0]
    out = np.full(n, np.inf)
    np.minimum.at(out, row, dist)
    return out


def run() -> None:
    P.mkdir(parents=True, exist_ok=True)
    S.mkdir(parents=True, exist_ok=True)
    (P / ".gitignore").write_text("*\n", encoding="utf-8")
    D = pd.read_csv(IDX / "spatial_index.csv", low_memory=False).sort_values(["year", "task", "row_index"])
    pos = pd.read_csv(IDX / "candidate_locations.csv")
    pos = pos[pos.role.isin(["reference", "gee"])].copy()
    pos["x"], pos["y"] = Transformer.from_crs(4326, 32650, always_xy=True).transform(
        pos.longitude.to_numpy(), pos.latitude.to_numpy()
    )
    pos = pos.drop_duplicates(["uid", "x", "y"])
    assert len(D) == D.uid.nunique() == pos.uid.nunique() == 35140

    # Pre-slice per (year, task)
    slices = {}
    for (year, task), b in D.groupby(["year", "task"], sort=False):
        b = b.reset_index(drop=True)
        sel = pos[pos.uid.isin(b.uid)]
        row = pd.Index(b.uid).get_indexer(sel.uid)
        xy = sel[["x", "y"]].to_numpy()
        assert np.array_equal(b.row_index.to_numpy(), np.arange(len(b))) and len(np.unique(row)) == len(b)
        slices[(year, task)] = (b, row, xy)

    b5_diag = []
    matched_diag = []
    b5_support = []
    rep_summary = []

    for cfg in REPLICATES:
        rep = cfg["rep"]
        seed = cfg["seed"]
        dx = cfg["dx_m"]
        dy = cfg["dy_m"]

        b5_frames = []
        matched_frames = []
        b5_dists = []
        m_dists = []

        for (year, task), (b, row, xy) in slices.items():
            y = b.label.to_numpy()
            n = len(b)
            cls = np.unique(y)
            target = (cls >= 10) if task != "Land" else np.ones(len(cls), dtype=bool)

            g, n_cells = build_groups(row, xy, dx, dy, n)
            fold = choose_folds(y, g, seed)
            assert len(np.unique(fold)) == 3

            mf = b[["year", "task", "row_index", "label"]].copy()
            mf["fold"] = fold
            mf["group_id"] = g

            for f in (1, 2, 3):
                te = fold == f
                tr_raw = ~te
                tr = tr_raw & (nearest_dist(row, xy, te, n) >= BUFFER_M)
                assert not (set(g[tr]) & set(g[te]))
                mf[f"train{f}"] = tr

                dist = nearest_dist(row, xy, tr, n)[te]
                assert dist.min() >= BUFFER_M
                b5_dists.extend(dist)

                nr = np.array([int((y[tr] == l).sum()) for l in cls])
                nt = np.array([int((y[te] == l).sum()) for l in cls])
                b5_diag.append(
                    dict(
                        rep=rep, seed=seed, dx_m=dx, dy_m=dy, year=year, task=task, fold=f,
                        grid_cells=n_cells, groups=int(len(np.unique(g))),
                        train=int(tr.sum()), test=int(te.sum()), removed=int(n - tr.sum() - te.sum()),
                        train_missing=int((nr == 0).sum()), test_missing=int((nt == 0).sum()),
                        target_train_missing=int((nr[target] == 0).sum()),
                        target_test_missing=int((nt[target] == 0).sum()),
                        unseen_test_rows=int(nt[nr == 0].sum()),
                        min_m=float(dist.min()), p05_m=float(np.quantile(dist, 0.05)), median_m=float(np.median(dist)),
                    )
                )
                for l, v, w in zip(cls, nr, nt):
                    b5_support.append(
                        dict(
                            rep=rep, year=year, task=task, fold=f, label=int(l),
                            class_name=b.loc[b.label == l, "class_name"].iloc[0],
                            groups_with_label=int(len(set(g[y == l]))),
                            train_n=int(v), test_n=int(w),
                        )
                    )
            b5_frames.append(mf)

            # Build matched random control for this replicate (exact same role counts per year/task/label)
            mmf = mf.drop(columns="group_id").copy()
            role = ["fold", "train1", "train2", "train3"]
            rng = np.random.default_rng(seed)
            for _, d_sub in mf.groupby("label"):
                perm = rng.permutation(d_sub.index)
                for c in role:
                    mmf.loc[d_sub.index, c] = mf.loc[perm, c].to_numpy()
            for c in role:
                pd.testing.assert_series_equal(
                    mf.groupby(["label", c]).size(),
                    mmf.groupby(["label", c]).size(),
                )
            matched_frames.append(mmf)

            for f in (1, 2, 3):
                tr = mmf[f"train{f}"].to_numpy()
                te = mmf["fold"].to_numpy() == f
                assert not (tr & te).any()
                dist_m = nearest_dist(row, xy, tr, n)[te]
                m_dists.extend(dist_m)
                matched_diag.append(
                    dict(
                        rep=rep, seed=seed, year=year, task=task, fold=f,
                        train=int(tr.sum()), test=int(te.sum()),
                        min_m=float(dist_m.min()), median_m=float(np.median(dist_m)),
                        near_1km_pct=float(100.0 * (dist_m < BUFFER_M).mean()),
                    )
                )

        b5_all = pd.concat(b5_frames, ignore_index=True)
        m_all = pd.concat(matched_frames, ignore_index=True)
        b5_all.to_csv(P / f"B5_rep{rep}_manifest.csv", index=False)
        m_all.to_csv(P / f"Matched_rep{rep}_manifest.csv", index=False)

        d_sub = [r for r in b5_diag if r["rep"] == rep]
        b5_arr = np.asarray(b5_dists)
        m_arr = np.asarray(m_dists)
        rep_summary.append(
            dict(
                rep=rep, seed=seed, dx_m=dx, dy_m=dy,
                b5_train_missing=sum(r["train_missing"] for r in d_sub),
                b5_test_missing=sum(r["test_missing"] for r in d_sub),
                b5_target_train_missing=sum(r["target_train_missing"] for r in d_sub),
                b5_target_test_missing=sum(r["target_test_missing"] for r in d_sub),
                b5_unseen_test_rows=sum(r["unseen_test_rows"] for r in d_sub),
                b5_removed=sum(r["removed"] for r in d_sub),
                b5_min_m=float(b5_arr.min()),
                b5_median_m=float(np.median(b5_arr)),
                matched_median_m=float(np.median(m_arr)),
                matched_near_1km_pct=float(100.0 * (m_arr < BUFFER_M).mean()),
            )
        )

    pd.DataFrame(b5_diag).to_csv(S / "b5_shifted_fold_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matched_diag).to_csv(S / "matched_shifted_fold_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(b5_support).to_csv(S / "b5_shifted_class_support.csv", index=False, encoding="utf-8-sig")
    rep_df = pd.DataFrame(rep_summary)
    rep_df.to_csv(S / "shifted_replicate_summary.csv", index=False, encoding="utf-8-sig")
    print(rep_df.round(2).to_string(index=False))


if __name__ == "__main__":
    run()
