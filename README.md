# Do Precomputed Geospatial Foundation Model Embeddings Replace or Complement Satellite Time Series?

Core experimental code for the Jiangsu land-use and seasonal crop classification benchmark (2023–2025).

## Repository Structure

```text
.
├── 01_random_forest/
│   ├── run_rf_experiments.py        # Same-year (fixed & 5-split), majority-class downsampling, cross-year RF & transfer loss
│   └── run_grouped_importance.py    # Class-wise grouped permutation importance (5 splits × 20 permutations, 4 fusion pairs)
├── 02_deep_learning/
│   └── run_same_year_dl.py          # Same-year BiLSTM, Embedding-MLP, and S2-BiLSTM+Embedding fusion (10 models, 5 seeds)
├── 03_spatial_validation/
│   ├── build_splits.py              # 5 origin-shifted 5 km buffered spatial block CV (1 km buffer) + matched random controls
│   ├── run_rf.py                    # 500-tree RF training across B5, Matched, and three-region LORO
│   ├── score_shifted5.py            # Replicate pooling and mean ± SD summary tables (Table S6)
│   └── score_loro_thresholded.py    # Three-region LORO scoring with active-fold train_n >= 20 audit (Table S7)
├── requirements.txt
└── .gitignore
```

## Expected Input Layout (Authorized Data)

Place the matched complete-case feature tables (`{year}_{task}_Merged_clean.csv` for `year` ∈ `{2023, 2024, 2025}`, `task` ∈ `{Land, X, Q}`) and split manifests under `data/`:

```text
data/
├── complete_case/        # 9 matched complete-case CSVs (35,140 records total; 2023–2024 include band_1_esd..band_12_esd)
├── manifests/            # fixed_split_manifest.csv (seed=42) & repeated_split_manifest.csv (seeds 42, 100, 2023, 888, 999)
└── spatial_index/        # Private spatial validation tables (spatial_index.csv, candidate_locations.csv, region_index.csv)
```

Split manifests are per-table class-stratified 70/30 partitions generated with `sklearn.model_selection.train_test_split(..., test_size=0.3, random_state=seed, stratify=labels)` for seeds `42, 100, 2023, 888, 999`. ESD monthly quantized indices (2023–2024) are automatically decoded to continuous latent features following the official FSQ specification.

## End-to-End Execution Commands

```bash
# 1. Environment setup
python -m venv .venv
pip install -r requirements.txt

# 2. Primary Random Forest experiments (writes outputs/rf_results/ including Target_Macro_F1 and cross_year_transfer_loss.csv)
python 01_random_forest/run_rf_experiments.py --stage all --n-estimators 500 --n-jobs -1

# 3. Class-wise grouped permutation importance (writes outputs/grouped_importance/)
python 01_random_forest/run_grouped_importance.py --n-estimators 500 --n-jobs -1

# 4. Same-year Deep Learning benchmark (writes outputs/dl_results/ including Target_Macro_F1 and run_results_summary.csv)
python 02_deep_learning/run_same_year_dl.py

# 5. Two-tier spatial validation (reads data/complete_case/, data/spatial_index/, and outputs/rf_results/; writes outputs/spatial_validation/)
python 03_spatial_validation/build_splits.py
python 03_spatial_validation/run_rf.py --protocols B5 Matched LORO --workers 16 --jobs 1
python 03_spatial_validation/score_shifted5.py
python 03_spatial_validation/score_loro_thresholded.py
```

## Metric Convention

- `OA`: overall accuracy across all test samples in each task.
- `Macro_F1`: unweighted mean F1 across all predicted classes (7 for `Land`, 10 for `X` and `Q`).
- `Target_Macro_F1` (**manuscript primary F1**): unweighted mean F1 across the 7 land-use classes for `Land`, or across the 4 target crop classes (`class_label >= 10`) for `X` and `Q`, while retaining all multi-class confusions with background land covers.

## Data Availability & Privacy Note

No ground-reference sample tables, geographic coordinates, or row-level split manifests are included in this repository due to field-survey privacy and project-specific data restrictions. Precomputed embedding products (GSE-V1 / AlphaEarth, TESSERA, OlmoEarth, and ESD) and Sentinel-2 / Sentinel-1 / Landsat 8–9 imagery are publicly accessible from their respective providers.
