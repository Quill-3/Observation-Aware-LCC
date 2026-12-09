"""Model comparisons, feature ablations and evaluation under optical gaps."""

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

from config import CLASS_NAMES, FILL_VALUE, N_CLASSES, N_MONTHS, PERTURBATION_SEED, S2_FEATURES
from features import GROUP_SIZES, temporal_inputs
from models import fit_tempcnn, fit_tree, predict_tempcnn


ABLATIONS = {
    "Full": "MSET",
    "Full - M": "SET",
    "Full - S": "MET",
    "Full - E": "MST",
    "Full - T": "MSE",
    "M+T": "MT",
    "S+T": "ST",
}
TEMPCNN_NAMES = ("Value-TempCNN", "Linear-interpolation TempCNN", "VMC-TempCNN")
TREE_MODELS = {"Hybrid-LightGBM": "lightgbm", "RF-stat": "rf"}
LABELS = np.arange(N_CLASSES)
MISSINGNESS_STRATA = ("[0, 0.15)", "[0.15, 0.30)", "[0.30, 0.50)", "[0.50, 1]")


def select_groups(groups, selection):
    """Concatenate selected groups in M, S, E, T order, e.g. 'MST' or 'M+S+T'."""
    keys = selection.replace("+", "").replace(" ", "")
    if not keys or not set(keys).issubset(GROUP_SIZES) or len(set(keys)) != len(keys):
        raise ValueError(f"Invalid feature group selection: {selection}")
    return np.concatenate([groups[key] for key in GROUP_SIZES if key in keys], axis=1)


def comparison_inputs(vmc, builder):
    """Build the five standard comparison inputs with fixed summary fill values."""
    groups, rf_stat = builder.transform(vmc)
    inputs = {"Hybrid-LightGBM": select_groups(groups, "MSET"), "RF-stat": rf_stat}
    inputs.update(zip(TEMPCNN_NAMES, temporal_inputs(vmc)))
    return inputs


def fit_comparison_models(train_inputs, train_y, val_inputs, val_y, seed, device=None):
    """Fit the five comparison models for one seed."""
    models = {
        name: fit_tree(classifier, train_inputs[name], train_y, val_inputs[name], val_y, seed)
        for name, classifier in TREE_MODELS.items()
    }
    for name in TEMPCNN_NAMES:
        models[name] = fit_tempcnn(train_inputs[name], train_y, val_inputs[name], val_y, seed, device)
    return models


def predict_comparison_models(models, inputs):
    """Predict in sample order with the fitted five-model comparison or a subset."""
    return {
        name: predict_tempcnn(model, inputs[name]) if name in TEMPCNN_NAMES else model.predict(inputs[name])
        for name, model in models.items()
    }


def classification_metrics(y_true, y_pred):
    """Compute OA, nine-class Macro-F1, kappa and class-specific metrics."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0,
    )
    return {
        "oa": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=LABELS)),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(CLASS_NAMES, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS),
    }


def fit_group_model(classifier, selection, train_groups, train_y, val_groups, val_y, seed):
    """Fit a tree model using one feature selection, including any ABLATIONS entry."""
    return fit_tree(classifier, select_groups(train_groups, selection), train_y,
                    select_groups(val_groups, selection), val_y, seed)


def cross_classifier_comparison(train_groups, train_y, val_groups, val_y, test_groups, test_y, seed):
    """Compare M+S+T with M+S+E+T within each tree classifier for one seed."""
    results = {}
    for classifier in ("rf", "xgboost", "lightgbm"):
        metrics = {}
        for groups in ("MST", "MSET"):
            model = fit_group_model(classifier, groups, train_groups, train_y, val_groups, val_y, seed)
            pred = model.predict(select_groups(test_groups, groups))
            metrics[groups] = classification_metrics(test_y, pred)
        metrics["delta_macro_f1"] = metrics["MSET"]["macro_f1"] - metrics["MST"]["macro_f1"]
        results[classifier] = metrics
    return results


def natural_missingness_strata(vmc, y_true, y_pred):
    """Summarize fixed-stratum sample sizes, reference labels and performance."""
    valid_month = vmc.mask[:, :, :len(S2_FEATURES)].any(axis=-1)
    rate = 1 - valid_month.mean(axis=1)
    strata = np.digitize(rate, (0.15, 0.30, 0.50))
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    results = {}
    for i, name in enumerate(MISSINGNESS_STRATA):
        keep = strata == i
        n = int(keep.sum())
        metrics = classification_metrics(y_true[keep], y_pred[keep]) if n else None
        results[name] = {
            "n_samples": n,
            "class_counts": np.bincount(y_true[keep], minlength=N_CLASSES),
            "oa": metrics["oa"] if n else np.nan,
            "macro_f1": metrics["macro_f1"] if n else np.nan,
        }
    return results


def month_removal_masks(n_samples, seed=PERTURBATION_SEED):
    """Yield the nine fixed sample-by-month masks for a given test row order."""
    shape = (n_samples, N_MONTHS)
    rows = np.arange(n_samples)[:, None]
    for n in (1, 2, 3, 4):
        scores = np.random.default_rng(seed + n).random(shape)
        selected = np.argpartition(scores, n - 1, axis=1)[:, :n]
        mask = np.zeros(shape, dtype=bool)
        mask[rows, selected] = True
        yield f"random_{n}", mask
    for n in (2, 3, 4):
        start = np.random.default_rng(seed + 100 + n).integers(0, N_MONTHS - n + 1, size=n_samples)
        mask = np.zeros(shape, dtype=bool)
        mask[rows, start[:, None] + np.arange(n)] = True
        yield f"consecutive_{n}", mask
    for name, window in (("april_june", slice(3, 6)), ("july_september", slice(6, 9))):
        mask = np.zeros(shape, dtype=bool)
        mask[:, window] = True
        yield name, mask


def remove_optical_months(values, counts, drop_mask):
    """Return copies with the 11 Sentinel-2 channels removed in selected months."""
    values = np.array(values, dtype=np.float64, copy=True)
    counts = np.array(counts, copy=True)
    if drop_mask.shape != values.shape[:2] or drop_mask.dtype != bool:
        raise ValueError("drop_mask must be a boolean array of shape (N, 12)")
    optical_values = values[:, :, :len(S2_FEATURES)]
    optical_counts = counts[:, :, :len(S2_FEATURES)]
    optical_values[drop_mask] = FILL_VALUE
    optical_counts[drop_mask] = 0
    return values, counts


def evaluate_month_removal(models, preprocessor, builder, values, counts, terrain, y_true,
                           seed=PERTURBATION_SEED):
    """Rebuild all inputs per condition and score the same fitted models."""
    base_vmc = preprocessor.transform(values, counts, terrain)
    base_inputs = comparison_inputs(base_vmc, builder)
    base_predictions = predict_comparison_models(models, base_inputs)
    base = {name: classification_metrics(y_true, pred) for name, pred in base_predictions.items()}
    results = {"original": base}
    for condition, mask in month_removal_masks(len(base_vmc.value), seed):
        stress_values, stress_counts = remove_optical_months(values, counts, mask)
        stress_vmc = preprocessor.transform(stress_values, stress_counts, terrain)
        predictions = predict_comparison_models(models, comparison_inputs(stress_vmc, builder))
        results[condition] = {}
        for name, pred in predictions.items():
            metrics = classification_metrics(y_true, pred)
            metrics["delta_oa"] = metrics["oa"] - base[name]["oa"]
            metrics["delta_macro_f1"] = metrics["macro_f1"] - base[name]["macro_f1"]
            results[condition][name] = metrics
    return results
