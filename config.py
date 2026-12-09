"""Data conventions and model defaults."""

S2_FEATURES = ("B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDWI", "MNDWI", "NDBI", "EVI")
S1_FEATURES = ("VVdB", "VHdB", "VVVH_ratio", "VVminusVH")
DYNAMIC_FEATURES = S2_FEATURES + S1_FEATURES
TERRAIN_FEATURES = ("DEM", "slope")
CLASS_NAMES = (
    "Cropland", "Forest", "Shrubland", "Grassland", "Water", "Snow and ice",
    "Barren land", "Impervious surface", "Wetland",
)
N_MONTHS = 12
N_CLASSES = len(CLASS_NAMES)
FILL_VALUE = -9999.0
SEEDS = (42, 3407, 2024)
PAPER_SPLIT_SIZES = {"train_2023": 72_000, "validation_2023": 18_000, "test_2024": 22_500}

# Defaults follow the earlier implementations. Final-run settings are unavailable.
RF_PARAMS = {"n_estimators": 400, "class_weight": "balanced_subsample", "n_jobs": -1}
XGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
}
LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.2,
    "reg_lambda": 0.4,
    "n_jobs": -1,
    "verbosity": -1,
}
LGBM_PATIENCE = 100
TEMPCNN_PARAMS = {
    "hidden_dim": 64,
    "num_layers": 3,
    "kernel_size": 3,
    "dropout": 0.2,
    "classifier_hidden_dims": (64, 32),
    "batch_size": 1024,
    "epochs": 40,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "patience": 6,
}

# Month windows and the mask seed follow the earlier observation experiments.
PERTURBATION_SEED = 20240806
GROWING_MONTHS = slice(3, 9)
EARLY_MONTHS = slice(0, 3)
LATE_MONTHS = slice(9, 12)
