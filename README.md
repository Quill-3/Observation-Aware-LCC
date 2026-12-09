# Observation-Aware Feature Representation for Land Cover Classification from Incomplete Satellite Image Time Series

This repository contains a reference implementation of the manuscript's observation-aware feature representation and Hybrid-LightGBM classifier. It includes VMC encoding, the 694-feature representation, four classification baselines, feature-group ablations, matched tree classifier comparisons, and evaluation under natural and controlled optical observation gaps.

## Code Structure

- `preprocessing.py` fits training-subset normalization and encodes monthly values, validity masks, and normalized observation counts.
- `features.py` builds the M, S, E, and T groups, the RF-stat input, and the three TempCNN inputs.
- `models.py` defines and fits LightGBM, Random Forest, XGBoost, and the shared TempCNN backbone.
- `experiments.py` provides comparison and prediction functions, feature selection, optical-month removal, and evaluation metrics.
- `config.py` records feature order, class order, seeds, and model defaults.

## Input Data

Provide each partition as aligned NumPy arrays in the same sample order.

| Array | Shape | Contents |
| --- | --- | --- |
| `values` | `(N, 12, 15)` | Unstandardized monthly composites in January-to-December order |
| `counts` | `(N, 12, 15)` | Nonnegative counts of valid acquisitions for the corresponding values |
| `terrain` | `(N, 2)` | DEM and slope, in that order |
| `y` | `(N,)` | Integer class indices `0` to `8` in `CLASS_NAMES` order. Convert CLCD codes `1` to `9` once. |

The dynamic channels follow `DYNAMIC_FEATURES` in `config.py`. A month-variable entry is valid when its count is positive and its value is finite and differs from `-9999`. Encode missing composites as `-9999` or `NaN`, with count zero. Monthly values are zero-filled in standardized units, which corresponds to training feature-month mean imputation. Missing terrain values are also zero-filled after standardization. Annual statistics use observed months only.

Supply separate 2023 training and validation partitions and a 2024 test partition. The manuscript reports 72,000, 18,000, and 22,500 samples, respectively. Fit `Preprocessor` on training arrays and `FeatureBuilder` on the resulting training VMC. Reuse both objects to prepare validation and test inputs.

From the repository directory, use `comparison_inputs`, `fit_comparison_models`, and `predict_comparison_models` for the five-model comparison. `fit_group_model` accepts the selections in `ABLATIONS`, and `cross_classifier_comparison` compares the 272- and 694-feature inputs within each classifier. `evaluate_month_removal` takes fitted comparison models and the original test arrays. It rebuilds inputs with fixed training parameters and shares a sample-by-month mask across models for each condition. OA and F1 scores and their changes are returned as fractions.

## Dependencies and Availability

Dependencies are listed in `requirements.txt`. Supply pre-extracted Sentinel-2 and Sentinel-1 monthly observations, their valid acquisition counts, terrain, and labels separately. The release contains no datasets or checkpoints.

The earlier extraction used Sentinel-2 SR Harmonized and Cloud Probability, Sentinel-1 GRD FLOAT (IW, VV/VH), SRTM elevation and derived slope, and annual CLCD reference labels. It sampled monthly composites at 30 m. Its optical screening used scene cloud cover below 80% and cloud probability below 60% where available, rejected SCL cloud and shadow flags, and retained qualifying snow and ice.

Model defaults and the mask seed follow the earlier implementation. The 47 descriptors retain its mask-based definitions, including the April-September window shared by the overall growing- and peak-season descriptors. Natural strata treat a month as available when at least one Sentinel-2 variable is valid. The reference code uses generated masks and does not preserve the final-run masks or settings.
