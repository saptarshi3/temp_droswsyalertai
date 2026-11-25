"""Personal-Adaptive Normalisation Modules for PMTFF v2.

Formulates two rigorously separated operating modes:
  - Mode 1: CohortRobustNormalizer (Subject-Independent Robust Normalization)
    Strictly fitted on training participants; used for zero-shot driver entry.
  - Mode 2: AlertCalibratedNormalizer (Alert-Calibrated Personalization)
    Calibrated on the participant's Alert driving reference windows, with
    dispersion flooring via cohort scaling prior. Mode 2 evaluates strictly on
    the non-alert (Low Vigilance and Drowsy) sessions to prevent calibration contamination.
"""

from typing import Dict, Any, Optional, Union
import numpy as np
import pandas as pd


class CohortRobustNormalizer:
    """Mode 1: Cohort-level robust normalization using Median and Interquartile Range (IQR).

    Guarantees that no test-subject statistics leak into scaling parameters.
    Handles low/zero variance features with regularized epsilon flooring.
    """

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = float(epsilon)
        self.median_: Optional[np.ndarray] = None
        self.iqr_: Optional[np.ndarray] = None
        self.feature_names_: Optional[list] = None
        self.n_features_: Optional[int] = None

    def fit(self, X: Union[np.ndarray, pd.DataFrame]) -> "CohortRobustNormalizer":
        """Fit median and IQR statistics strictly on the training partition."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_mat = X.to_numpy(dtype=np.float64)
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        if X_mat.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_mat.shape}")

        self.n_features_ = X_mat.shape[1]
        self.median_ = np.nanmedian(X_mat, axis=0)

        q75 = np.nanpercentile(X_mat, 75, axis=0)
        q25 = np.nanpercentile(X_mat, 25, axis=0)
        raw_iqr = q75 - q25

        # Regularize zero or near-zero IQR using sample standard deviation or epsilon
        std = np.nanstd(X_mat, axis=0)
        iqr_floored = np.where(raw_iqr > self.epsilon, raw_iqr, np.where(std > self.epsilon, std, 1.0))
        self.iqr_ = iqr_floored

        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Apply robust scaling (X - median) / (iqr + eps)."""
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("CohortRobustNormalizer is not fitted yet.")

        if isinstance(X, pd.DataFrame):
            X_mat = X.to_numpy(dtype=np.float64)
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        if X_mat.shape[1] != self.n_features_:
            raise ValueError(f"Feature count mismatch: expected {self.n_features_}, got {X_mat.shape[1]}")

        scaled = (X_mat - self.median_) / (self.iqr_ + self.epsilon)
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epsilon": self.epsilon,
            "median": self.median_.tolist() if self.median_ is not None else None,
            "iqr": self.iqr_.tolist() if self.iqr_ is not None else None,
            "feature_names": self.feature_names_,
            "n_features": self.n_features_,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CohortRobustNormalizer":
        norm = cls(epsilon=data.get("epsilon", 1e-6))
        if data.get("median") is not None:
            norm.median_ = np.asarray(data["median"], dtype=np.float64)
        if data.get("iqr") is not None:
            norm.iqr_ = np.asarray(data["iqr"], dtype=np.float64)
        norm.feature_names_ = data.get("feature_names")
        norm.n_features_ = data.get("n_features")
        return norm


class AlertCalibratedNormalizer:
    """Mode 2: Personalized calibration using participant-specific Alert driving baseline.

    Uses the initial Alert reference windows (e.g. first 2 minutes of alert driving)
    to compute personal median and IQR, regularized with cohort dispersion prior:
        s_p = IQR(x_{p, alert}) + gamma * s_cohort
    where gamma = 0.15 is the dispersion flooring hyperparameter.

    IMPORTANT PROTOCOL REQUIREMENT:
    Alert windows used for calibration must NOT be used as test samples.
    Mode 2 evaluation is strictly performed on held-out Low Vigilance and Drowsy sessions.
    """

    def __init__(self, cohort_iqr: np.ndarray, gamma: float = 0.15, epsilon: float = 1e-6):
        self.cohort_iqr = np.asarray(cohort_iqr, dtype=np.float64)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.personal_median_: Optional[np.ndarray] = None
        self.personal_scale_: Optional[np.ndarray] = None

    def fit(self, X_alert: Union[np.ndarray, pd.DataFrame]) -> "AlertCalibratedNormalizer":
        """Compute personal baseline from alert reference windows."""
        if isinstance(X_alert, pd.DataFrame):
            X_mat = X_alert.to_numpy(dtype=np.float64)
        else:
            X_mat = np.asarray(X_alert, dtype=np.float64)

        if X_mat.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_mat.shape}")

        if X_mat.shape[1] != len(self.cohort_iqr):
            raise ValueError(f"Feature count mismatch: expected {len(self.cohort_iqr)}, got {X_mat.shape[1]}")

        # Compute personal median
        self.personal_median_ = np.nanmedian(X_mat, axis=0)

        # Compute personal IQR on alert samples
        if X_mat.shape[0] >= 2:
            q75 = np.nanpercentile(X_mat, 75, axis=0)
            q25 = np.nanpercentile(X_mat, 25, axis=0)
            personal_iqr = q75 - q25
        else:
            personal_iqr = np.zeros_like(self.cohort_iqr)

        # Shrinkage / regularized dispersion flooring with cohort prior
        self.personal_scale_ = personal_iqr + self.gamma * self.cohort_iqr

        # Safeguard against zero scale
        self.personal_scale_ = np.where(self.personal_scale_ > self.epsilon, self.personal_scale_, 1.0)

        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Calibrate test windows relative to personal alert baseline."""
        if self.personal_median_ is None or self.personal_scale_ is None:
            raise RuntimeError("AlertCalibratedNormalizer is not calibrated yet.")

        if isinstance(X, pd.DataFrame):
            X_mat = X.to_numpy(dtype=np.float64)
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        scaled = (X_mat - self.personal_median_) / (self.personal_scale_ + self.epsilon)
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X_alert: Union[np.ndarray, pd.DataFrame], X_target: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        self.fit(X_alert)
        return self.transform(X_target)
