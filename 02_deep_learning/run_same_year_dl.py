"""Same-year deep learning benchmarks (BiLSTM, Embedding-MLP, and S2-BiLSTM+Embedding fusion).

Matches Manuscript Section 2.7, Fig. 5, and Supplementary Note S1:
- Uses the shared fixed 70/30 stratified split manifest (`fixed_split_manifest.csv`, seed=42)
- Evaluates 2023-2025 across Land, X, and Q (10 models; ESD models cover 2023-2024)
- Five random initialization seeds (42, 100, 2023, 888, 999)
- Stratified 85/15 inner train/validation split; StandardScaler fit strictly on inner training rows (no leakage)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "01_random_forest") not in sys.path:
    sys.path.insert(0, str(ROOT / "01_random_forest"))

from run_rf_experiments import (  # noqa: E402
    DEFAULT_INPUT_DIR,
    DEFAULT_MANIFEST_DIR,
    REPEATED_SPLIT_SEEDS,
    S2_SUFFIXES,
    TASKS,
    YEARS,
    augment_with_unpacked_esd,
    partition_from_manifest,
    read_table,
)


class TemporalClassifier(nn.Module):
    def __init__(self, sequence_dim: int, static_dim: int, n_classes: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=sequence_dim,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Sequential(
            nn.Linear(128 + static_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, sequence: torch.Tensor, static: torch.Tensor | None) -> torch.Tensor:
        _, (hidden, _) = self.lstm(sequence)
        rep = torch.cat((hidden[-2], hidden[-1]), dim=1)
        if static is not None:
            rep = torch.cat((rep, static), dim=1)
        return self.classifier(self.dropout(rep))


class StaticClassifier(nn.Module):
    def __init__(self, static_dim: int, n_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(static_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, static: torch.Tensor) -> torch.Tensor:
        return self.classifier(static)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

SEEDS = REPEATED_SPLIT_SEEDS  # (42, 100, 2023, 888, 999)
MODELS = (
    "S2-LSTM",
    "S1+S2+L8/9-LSTM",
    "GSE-V1-MLP",
    "TESSERA-MLP",
    "OLMoEarth-MLP",
    "ESD-MLP",
    "S2-LSTM+GSE-V1",
    "S2-LSTM+TESSERA",
    "S2-LSTM+OLMoEarth",
    "S2-LSTM+ESD",
)

STATIC_MATCHERS = {
    "GSE-V1": lambda c: len(c) == 3 and c.startswith("A") and c[1:].isdigit(),
    "TESSERA": lambda c: c.startswith("band_") and c.endswith("_tes"),
    "OLMoEarth": lambda c: c.startswith("olmoearth_") and c[len("olmoearth_"):].isdigit(),
    "ESD": lambda c: c.startswith("esd_m") and "_c" in c,
}


@dataclass(frozen=True)
class PreparedData:
    train_sequence: np.ndarray | None
    test_sequence: np.ndarray | None
    train_static: np.ndarray | None
    test_static: np.ndarray | None
    y_train: np.ndarray
    y_test: np.ndarray
    class_labels: list[str]
    sequence_shape: tuple[int, int] | None
    static_dim: int


def time_columns(columns: list[str], source: str) -> list[list[str]]:
    if source == "S2":
        candidates = [
            c for c in columns
            if "_" in c
            and c.split("_", 1)[0].isdigit()
            and not c.endswith("_multi")
            and any(c.endswith(sfx) for sfx in S2_SUFFIXES)
        ]
        expected_width = 13
    elif source == "MULTI":
        candidates = [c for c in columns if c.endswith("_multi")]
        expected_width = 12
    else:
        raise ValueError(f"Unknown time source: {source}")

    grouped: dict[int, list[str]] = {}
    for c in candidates:
        grouped.setdefault(int(c.split("_", 1)[0]), []).append(c)
    steps = sorted(grouped)
    if steps != list(range(len(steps))):
        raise ValueError(f"Non-contiguous temporal steps for {source}: {steps}")

    result = []
    for step in steps:
        step_cols = sorted(grouped[step], key=lambda v: v.split("_", 1)[1])
        if len(step_cols) != expected_width:
            raise ValueError(f"{source} step {step} has {len(step_cols)} features; expected {expected_width}")
        result.append(step_cols)
    return result


def scale_sequence(
    train: pd.DataFrame, test: pd.DataFrame, fit_indices: np.ndarray, groups: list[list[str]]
) -> tuple[np.ndarray, np.ndarray]:
    ordered = [c for g in groups for c in g]
    tr_raw = train[ordered].to_numpy(dtype=np.float32)
    te_raw = test[ordered].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(tr_raw[fit_indices])
    tr_sc = scaler.transform(tr_raw).astype(np.float32).reshape(len(train), len(groups), len(groups[0]))
    te_sc = scaler.transform(te_raw).astype(np.float32).reshape(len(test), len(groups), len(groups[0]))
    return tr_sc, te_sc


def scale_static(
    train: pd.DataFrame, test: pd.DataFrame, fit_indices: np.ndarray, columns: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    if not columns:
        raise ValueError("Static feature set is empty")
    tr_raw = train[columns].to_numpy(dtype=np.float32)
    te_raw = test[columns].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(tr_raw[fit_indices])
    return scaler.transform(tr_raw).astype(np.float32), scaler.transform(te_raw).astype(np.float32)


def encode_labels(train: pd.Series, test: pd.Series) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = sorted(train.astype(str).unique(), key=lambda v: int(v))
    mapping = {lbl: i for i, lbl in enumerate(labels)}
    unknown = sorted(set(test.astype(str)) - set(mapping))
    if unknown:
        raise ValueError(f"Test labels absent from training split: {unknown}")
    return (
        train.astype(str).map(mapping).to_numpy(dtype=np.int64),
        test.astype(str).map(mapping).to_numpy(dtype=np.int64),
        labels,
    )


def prepare_data(
    train: pd.DataFrame, test: pd.DataFrame, fit_indices: np.ndarray, model_name: str
) -> PreparedData:
    y_train, y_test, labels = encode_labels(train["__label"], test["__label"])
    columns = list(train.columns)
    sequence_source = None
    static_source = None
    if model_name == "S2-LSTM":
        sequence_source = "S2"
    elif model_name == "S1+S2+L8/9-LSTM":
        sequence_source = "MULTI"
    elif model_name.startswith("S2-LSTM+"):
        sequence_source = "S2"
        static_source = model_name.removeprefix("S2-LSTM+")
    elif model_name.endswith("-MLP"):
        static_source = model_name.removesuffix("-MLP")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    train_seq = test_seq = None
    seq_shape = None
    if sequence_source:
        groups = time_columns(columns, sequence_source)
        train_seq, test_seq = scale_sequence(train, test, fit_indices, groups)
        seq_shape = (len(groups), len(groups[0]))

    train_static = test_static = None
    static_dim = 0
    if static_source:
        static_cols = [c for c in columns if STATIC_MATCHERS[static_source](c)]
        if static_source == "ESD":
            assert len(static_cols) == 72, f"Expected 72 FSQ-unpacked ESD dims, got {len(static_cols)}"
        train_static, test_static = scale_static(train, test, fit_indices, static_cols)
        static_dim = len(static_cols)

    return PreparedData(
        train_sequence=train_seq,
        test_sequence=test_seq,
        train_static=train_static,
        test_static=test_static,
        y_train=y_train,
        y_test=y_test,
        class_labels=labels,
        sequence_shape=seq_shape,
        static_dim=static_dim,
    )


def _logits(model: nn.Module, seq: torch.Tensor | None, static: torch.Tensor | None) -> torch.Tensor:
    if seq is None:
        assert static is not None
        return model(static)
    return model(seq, static)


def train_and_eval(
    data: PreparedData,
    inner_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    set_seed(seed)
    n_classes = len(data.class_labels)
    if data.sequence_shape is None:
        model: nn.Module = StaticClassifier(data.static_dim, n_classes)
    else:
        model = TemporalClassifier(data.sequence_shape[1], data.static_dim, n_classes)
    model.to(device)

    tr_s = None if data.train_sequence is None else torch.from_numpy(data.train_sequence[inner_idx]).to(device)
    tr_x = None if data.train_static is None else torch.from_numpy(data.train_static[inner_idx]).to(device)
    tr_y = torch.from_numpy(data.y_train[inner_idx]).to(device)

    va_s = None if data.train_sequence is None else torch.from_numpy(data.train_sequence[val_idx]).to(device)
    va_x = None if data.train_static is None else torch.from_numpy(data.train_static[val_idx]).to(device)
    va_y = data.y_train[val_idx]

    if tr_s is None:
        assert tr_x is not None
        ds = TensorDataset(tr_x, tr_y)
    elif tr_x is None:
        ds = TensorDataset(tr_s, tr_y)
    else:
        ds = TensorDataset(tr_s, tr_x, tr_y)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_score = -np.inf
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            if tr_s is None:
                bs, bx, by = None, batch[0], batch[1]
            elif tr_x is None:
                bs, bx, by = batch[0], None, batch[1]
            else:
                bs, bx, by = batch
            loss = crit(_logits(model, bs, bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vp = _logits(model, va_s, va_x).argmax(dim=1).cpu().numpy()
        score = f1_score(va_y, vp, average="macro", zero_division=0)
        if score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_s = None if data.test_sequence is None else torch.from_numpy(data.test_sequence).to(device)
        te_x = None if data.test_static is None else torch.from_numpy(data.test_static).to(device)
        pred = _logits(model, te_s, te_x).argmax(dim=1).cpu().numpy()
    return pred, best_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "dl_results")
    parser.add_argument("--years", nargs="+", default=list(YEARS), choices=YEARS)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--seeds", nargs="+", default=list(SEEDS), type=int)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = args.out_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    manifest = pd.read_csv(args.manifest_dir / "fixed_split_manifest.csv", dtype={"label": str})

    rows: list[dict] = []
    for year in args.years:
        for task in args.tasks:
            table = read_table(args.input_dir, year, task)
            if year != "2025" and all(f"band_{m}_esd" in table.columns for m in range(1, 13)):
                table, _ = augment_with_unpacked_esd(table)
            train_df = partition_from_manifest(table, manifest, year, task, "train", 42)
            test_df = partition_from_manifest(table, manifest, year, task, "test", 42)

            for model_name in args.models:
                if "ESD" in model_name and year == "2025":
                    continue
                for seed in args.seeds:
                    if "ESD" in model_name:
                        strat_labels, _, _ = encode_labels(train_df["__label"], test_df["__label"])
                    else:
                        strat_labels = train_df["__label"].astype(str)
                    inner_idx, val_idx = train_test_split(
                        np.arange(len(train_df)),
                        test_size=0.15,
                        random_state=seed,
                        stratify=strat_labels,
                    )
                    data = prepare_data(train_df, test_df, inner_idx, model_name)
                    pred, best_epoch = train_and_eval(
                        data, inner_idx, val_idx, seed, args.max_epochs, args.patience, args.batch_size, device
                    )
                    oa = float(accuracy_score(data.y_test, pred))
                    kappa = float(cohen_kappa_score(data.y_test, pred))
                    macro_f1 = float(f1_score(data.y_test, pred, average="macro", zero_division=0))
                    per_class_f1 = f1_score(
                        data.y_test, pred, labels=np.arange(len(data.class_labels)), average=None, zero_division=0
                    )
                    if task == "Land":
                        target_f1 = float(np.mean(per_class_f1))
                    else:
                        crop_mask = np.array([int(lbl) >= 10 for lbl in data.class_labels], dtype=bool)
                        target_f1 = float(np.mean(per_class_f1[crop_mask]))
                    rows.append(
                        {
                            "year": int(year),
                            "task": task,
                            "model": model_name,
                            "seed": seed,
                            "n_train": len(train_df),
                            "n_test": len(test_df),
                            "n_classes": len(data.class_labels),
                            "n_timesteps": 0 if data.sequence_shape is None else data.sequence_shape[0],
                            "sequence_features": 0 if data.sequence_shape is None else data.sequence_shape[1],
                            "static_features": data.static_dim,
                            "best_epoch": best_epoch,
                            "device": str(device),
                            "OA": oa,
                            "Kappa": kappa,
                            "Macro_F1": macro_f1,
                            "Target_Macro_F1": target_f1,
                        }
                    )
                    safe_name = model_name.replace("/", "_")
                    cm = confusion_matrix(data.y_test, pred, labels=np.arange(len(data.class_labels)))
                    (cm_dir / f"{year}_{task}_{safe_name}_seed{seed}.json").write_text(
                        json.dumps({"labels": data.class_labels, "matrix": cm.tolist()}, indent=2),
                        encoding="utf-8",
                    )
                    print(
                        f"{year} {task} {model_name} seed={seed}: OA={oa:.4f}, Target_F1={target_f1:.4f}",
                        flush=True,
                    )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_dir / "run_results.csv", index=False)
    summary_df = res_df.groupby(["year", "task", "model"], as_index=False).agg(
        OA_mean=("OA", "mean"),
        OA_sd=("OA", "std"),
        Macro_F1_mean=("Macro_F1", "mean"),
        Macro_F1_sd=("Macro_F1", "std"),
        Target_Macro_F1_mean=("Target_Macro_F1", "mean"),
        Target_Macro_F1_sd=("Target_Macro_F1", "std"),
        n_seeds=("seed", "nunique"),
    )
    summary_df.to_csv(args.out_dir / "run_results_summary.csv", index=False)
    print(args.out_dir / "run_results.csv")


if __name__ == "__main__":
    main()
