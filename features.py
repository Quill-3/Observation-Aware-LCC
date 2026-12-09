"""Structured feature groups and temporal baseline inputs."""

from dataclasses import dataclass

import numpy as np

from config import EARLY_MONTHS, GROWING_MONTHS, LATE_MONTHS, S2_FEATURES


GROUP_SIZES = {"M": 180, "S": 90, "E": 422, "T": 2}
STAT_NAMES = ("mean", "std", "min", "max", "amplitude", "month_of_max")
S2_WIDTH = len(S2_FEATURES)


def annual_summaries(vmc):
    """Return six annual value summaries and the valid-month fraction per variable."""
    values, mask = vmc.value, vmc.mask
    count = mask.sum(axis=1)
    observed = count > 0
    total = np.where(mask, values, 0.0).sum(axis=1, dtype=np.float64)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=observed)
    centered = np.subtract(values, mean[:, None, :], out=np.zeros_like(values), where=mask)
    variance = np.divide(np.square(centered).sum(axis=1, dtype=np.float64), count,
                         out=np.full_like(total, np.nan), where=observed)

    minimum = np.where(mask, values, np.inf).min(axis=1)
    safe_max = np.where(mask, values, -np.inf)
    maximum = safe_max.max(axis=1)
    month_of_max = (safe_max.argmax(axis=1) + 1).astype(np.float32)
    minimum[~observed] = maximum[~observed] = month_of_max[~observed] = np.nan
    summaries = np.stack((mean, np.sqrt(variance), minimum, maximum,
                          maximum - minimum, month_of_max), axis=-1)
    summary = summaries.reshape(len(values), GROUP_SIZES["S"]).astype(np.float32)
    valid_ratio = mask.mean(axis=1).astype(np.float32)
    return summary, valid_ratio


def _longest_zero_run(density):
    current = np.zeros(len(density), dtype=np.int16)
    longest = np.zeros_like(current)
    for month in density.T:
        current = np.where(month == 0, current + 1, 0)
        longest = np.maximum(longest, current)
    return longest


def missingness_profile(mask):
    """Return the earlier protocol's 47 mask-based availability descriptors."""
    s2 = mask[:, :, :S2_WIDTH].mean(axis=-1)
    s1 = mask[:, :, S2_WIDTH:].mean(axis=-1)
    overall = mask.mean(axis=-1)
    s2_annual, s1_annual = s2.mean(axis=1), s1.mean(axis=1)
    annual = np.column_stack((1 - s2_annual, 1 - s1_annual, 1 - overall.mean(axis=1),
                              _longest_zero_run(s2), _longest_zero_run(overall),
                              s2_annual - s1_annual))
    seasons = ((s2, GROWING_MONTHS), (overall, GROWING_MONTHS),
               (overall, EARLY_MONTHS), (overall, GROWING_MONTHS), (overall, LATE_MONTHS))
    # The earlier protocol uses April-September for both overall growing and peak seasons.
    seasonal = np.column_stack([1 - density[:, months].mean(axis=1) for density, months in seasons])
    return np.concatenate((annual, seasonal, s2, s1, overall), axis=1).astype(np.float32)


def _flatten_monthly(array):
    """Flatten Sentinel-2 and Sentinel-1 blocks in the earlier source-major order."""
    n = len(array)
    n_months, n_features = array.shape[1:]
    s2 = array[:, :, :S2_WIDTH].reshape(n, n_months * S2_WIDTH)
    s1 = array[:, :, S2_WIDTH:].reshape(n, n_months * (n_features - S2_WIDTH))
    return np.concatenate((s2, s1), axis=1)


@dataclass
class FeatureBuilder:
    summary_fill: np.ndarray

    @classmethod
    def fit(cls, train_vmc):
        """Fit the median or modal fallback for each annual value summary."""
        summary, _ = annual_summaries(train_vmc)
        fill = np.zeros(summary.shape[1], dtype=np.float32)
        for column, values in enumerate(summary.T):
            observed = values[np.isfinite(values)]
            if column % len(STAT_NAMES) == len(STAT_NAMES) - 1:
                # June is the earlier fallback when a training mode is undefined.
                counts = np.bincount(observed.astype(int))
                fill[column] = counts.argmax() if counts.size else 6.0
            elif observed.size:
                fill[column] = np.median(observed)
        return cls(fill)

    def transform(self, vmc):
        """Build M, S, E and T along with the 107-column RF-stat input."""
        summary, valid_ratio = annual_summaries(vmc)
        summary = np.where(np.isfinite(summary), summary, self.summary_fill)
        availability = np.concatenate((_flatten_monthly(vmc.mask), _flatten_monthly(vmc.confidence),
                                       valid_ratio, missingness_profile(vmc.mask)), axis=1)
        # Zero in standardized units is the feature-month training mean.
        groups = {"M": _flatten_monthly(vmc.value), "S": summary, "E": availability, "T": vmc.terrain}
        rf_stat = np.concatenate((summary, valid_ratio, vmc.terrain), axis=1)
        return groups, rf_stat


def linear_interpolate_values(vmc):
    """Interpolate within samples with nearest-value extension at the ends."""
    filled = vmc.value.copy()
    months = np.arange(vmc.value.shape[1])
    for sample, feature in np.argwhere((~vmc.mask).any(axis=1) & vmc.mask.any(axis=1)):
        valid = vmc.mask[sample, :, feature]
        filled[sample, :, feature] = np.interp(months, months[valid], vmc.value[sample, valid, feature])
    return filled


def temporal_inputs(vmc):
    """Return the three TempCNN input arrays in value, interpolation and VMC order."""
    return vmc.value, linear_interpolate_values(vmc), np.concatenate(
        (vmc.value, vmc.mask, vmc.confidence), axis=-1,
    )
