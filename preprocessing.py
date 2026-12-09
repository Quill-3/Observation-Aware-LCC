"""Training-only standardization and Value-Mask-Confidence encoding."""

from dataclasses import dataclass

import numpy as np

from config import DYNAMIC_FEATURES, FILL_VALUE, N_MONTHS, TERRAIN_FEATURES


def _observation_arrays(values, counts, terrain):
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    terrain = np.asarray(terrain, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (N_MONTHS, len(DYNAMIC_FEATURES)):
        raise ValueError("values must have shape (N, 12, 15)")
    if counts.shape != values.shape or terrain.shape != (len(values), len(TERRAIN_FEATURES)):
        raise ValueError("counts must match values and terrain must have shape (N, 2)")
    return values, counts, terrain


def _valid_values(values):
    return np.isfinite(values) & (values != FILL_VALUE)


def _valid_observations(values, counts):
    return _valid_values(values) & np.isfinite(counts) & (counts > 0)


def _fit_zscore(values, valid):
    n = valid.sum(axis=0)
    mean = np.divide(np.where(valid, values, 0.0).sum(axis=0), n,
                     out=np.zeros(n.shape, dtype=np.float64), where=n > 0)
    centered = np.subtract(values, mean, out=np.zeros_like(values), where=valid)
    variance = np.divide(np.square(centered).sum(axis=0), n,
                         out=np.zeros_like(mean), where=n > 0)
    std = np.sqrt(variance)
    return mean, np.where(std > 0, std, 1.0)


def _standardize(values, valid, mean, std):
    centered = np.subtract(values, mean, out=np.zeros_like(values), where=valid)
    return (centered / std).astype(np.float32)


@dataclass
class VMC:
    """Monthly tensors of shape (N, 12, 15) and terrain of shape (N, 2)."""

    value: np.ndarray
    mask: np.ndarray
    confidence: np.ndarray
    terrain: np.ndarray


@dataclass
class Preprocessor:
    value_mean: np.ndarray
    value_std: np.ndarray
    terrain_mean: np.ndarray
    terrain_std: np.ndarray
    count_scale: np.ndarray

    @classmethod
    def fit(cls, values, counts, terrain):
        """Estimate parameters from the training subset."""
        values, counts, terrain = _observation_arrays(values, counts, terrain)
        if len(values) == 0:
            raise ValueError("The training subset must contain at least one sample")
        valid = _valid_observations(values, counts)
        value_mean, value_std = _fit_zscore(values, valid)
        terrain_mean, terrain_std = _fit_zscore(terrain, _valid_values(terrain))
        count_scale = np.ones(len(DYNAMIC_FEATURES), dtype=np.float64)
        for feature in range(len(DYNAMIC_FEATURES)):
            positive = counts[:, :, feature][valid[:, :, feature]]
            if positive.size:
                count_scale[feature] = np.quantile(positive, 0.95)
        return cls(value_mean, value_std, terrain_mean, terrain_std, count_scale)

    def transform(self, values, counts, terrain):
        """Apply fixed training parameters to a partition of monthly samples."""
        values, counts, terrain = _observation_arrays(values, counts, terrain)
        mask = _valid_observations(values, counts)
        value = _standardize(values, mask, self.value_mean, self.value_std)
        confidence = np.minimum(np.where(mask, counts, 0.0) / self.count_scale, 1.0)
        static = _standardize(terrain, _valid_values(terrain), self.terrain_mean, self.terrain_std)
        return VMC(value, mask, confidence.astype(np.float32), static)
