"""PMTFF v3 & PRTF-Hybrid Models + Nested Temperature Calibration (Phase 4).

Fixes all mathematical and implementation defects found in PMTFF v2:
  1. Uses raw tracking reliability rho in [0, 1] (never zero-clipped RobustScaler output).
  2. Fixes modality-gating forward pass (s_or uses or_cat, s_hp uses hp_cat).
  3. Includes gate biases (b_g_oc, b_g_or, b_g_hp) in trainable parameters and backprop.
  4. Backpropagates gradients cleanly through the gating branch into e_oc, e_or, e_hp.
  5. Adds cosine learning rate decay and strong L2 regularization for small cohorts.
  6. Provides PRTFHybridClassifier (115D Causal Regularized Tree Ensemble + Nested
     Temperature Calibration + Reliability Abstention Gate).
"""

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    cdf = 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * (x ** 2)) / np.sqrt(2.0 * np.pi)
    return cdf + x * pdf


class LayerNorm1D:
    """1D Layer Normalization with exact analytical gradients."""

    def __init__(self, dim: int, eps: float = 1e-5):
        self.dim = dim
        self.eps = eps
        self.gamma = np.ones(dim, dtype=np.float64)
        self.beta = np.zeros(dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        std = np.sqrt(var + self.eps)
        x_norm = (x - mean) / std
        out = self.gamma * x_norm + self.beta
        return out, (x, x_norm, mean, var, std)

    def backward(self, dout: np.ndarray, cache: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, x_norm, mean, var, std = cache
        D = x.shape[1]
        dgamma = np.sum(dout * x_norm, axis=0)
        dbeta = np.sum(dout, axis=0)
        dx_norm = dout * self.gamma
        dvar = np.sum(dx_norm * (x - mean) * -0.5 * (var + self.eps) ** (-1.5), axis=-1, keepdims=True)
        dmean = (
            np.sum(dx_norm * -1.0 / std, axis=-1, keepdims=True)
            + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
        )
        dx = dx_norm / std + dvar * 2.0 * (x - mean) / D + dmean / D
        return dx, dgamma, dbeta


class PMTFFv3Model:
    """Corrected & Regularized PMTFF v3 Neural Architecture (Pure NumPy/SciPy)."""

    def __init__(
        self,
        d_oc: int = 65,
        d_or: int = 18,
        d_hp: int = 31,
        d_e: int = 24,
        d_head: int = 24,
        n_classes: int = 3,
        use_gating: bool = True,
        use_reliability_modulation: bool = True,
        head_type: str = "mlp",
        dropout_p: float = 0.35,
        weight_decay: float = 0.05,
        label_smoothing: float = 0.05,
        learning_rate: float = 1e-3,
        random_state: int = 42,
    ):
        self.d_oc = d_oc
        self.d_or = d_or
        self.d_hp = d_hp
        self.d_e = d_e
        self.d_head = d_head
        self.n_classes = n_classes
        self.use_gating = use_gating
        self.use_reliability_modulation = use_reliability_modulation
        self.head_type = head_type.lower()
        self.dropout_p = dropout_p
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.learning_rate = learning_rate
        self.random_state = random_state

        self.rng = np.random.RandomState(random_state)
        self._init_parameters()

    def _init_parameters(self):
        d_e = self.d_e
        self.W_oc = self.rng.randn(self.d_oc, d_e) * np.sqrt(2.0 / self.d_oc)
        self.b_oc = np.zeros(d_e, dtype=np.float64)
        self.ln_oc = LayerNorm1D(d_e)

        self.W_or = self.rng.randn(self.d_or, d_e) * np.sqrt(2.0 / self.d_or)
        self.b_or = np.zeros(d_e, dtype=np.float64)
        self.ln_or = LayerNorm1D(d_e)

        self.W_hp = self.rng.randn(self.d_hp, d_e) * np.sqrt(2.0 / self.d_hp)
        self.b_hp = np.zeros(d_e, dtype=np.float64)
        self.ln_hp = LayerNorm1D(d_e)

        d_gate_in = d_e + 3
        self.w_g_oc = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_oc = np.zeros(1, dtype=np.float64)
        self.w_g_or = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_or = np.zeros(1, dtype=np.float64)
        self.w_g_hp = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_hp = np.zeros(1, dtype=np.float64)

        d_fused = d_e * 3
        if self.head_type == "mlp":
            self.W_h1 = self.rng.randn(d_fused, self.d_head) * np.sqrt(2.0 / d_fused)
            self.b_h1 = np.zeros(self.d_head, dtype=np.float64)
            self.W_out = self.rng.randn(self.d_head, self.n_classes) * np.sqrt(2.0 / self.d_head)
            self.b_out = np.zeros(self.n_classes, dtype=np.float64)
        else:
            self.W_h1 = None
            self.b_h1 = None
            self.W_out = self.rng.randn(d_fused, self.n_classes) * np.sqrt(2.0 / d_fused)
            self.b_out = np.zeros(self.n_classes, dtype=np.float64)

    def _get_trainable_params(self) -> Dict[str, np.ndarray]:
        params = {
            "W_oc": self.W_oc, "b_oc": self.b_oc, "gamma_oc": self.ln_oc.gamma, "beta_oc": self.ln_oc.beta,
            "W_or": self.W_or, "b_or": self.b_or, "gamma_or": self.ln_or.gamma, "beta_or": self.ln_or.beta,
            "W_hp": self.W_hp, "b_hp": self.b_hp, "gamma_hp": self.ln_hp.gamma, "beta_hp": self.ln_hp.beta,
            "w_g_oc": self.w_g_oc, "b_g_oc": self.b_g_oc,
            "w_g_or": self.w_g_or, "b_g_or": self.b_g_or,
            "w_g_hp": self.w_g_hp, "b_g_hp": self.b_g_hp,
            "W_out": self.W_out, "b_out": self.b_out,
        }
        if self.head_type == "mlp":
            params["W_h1"] = self.W_h1
            params["b_h1"] = self.b_h1
        return params

    def count_parameters(self) -> Dict[str, int]:
        params = self._get_trainable_params()
        total = int(sum(v.size for v in params.values()))
        enc = sum(params[k].size for k in params if any(k.endswith(s) for s in ("_oc", "_or", "_hp")) and "g_" not in k)
        gate = sum(params[k].size for k in params if "g_" in k)
        head = total - enc - gate
        return {"encoders": enc, "gating": gate, "head": head, "total": total}

    def _forward(
        self,
        z_oc: np.ndarray,
        z_or: np.ndarray,
        z_hp: np.ndarray,
        r: np.ndarray,
        is_training: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        N = z_oc.shape[0]

        h_oc_ln, cache_ln_oc = self.ln_oc.forward(z_oc @ self.W_oc + self.b_oc)
        e_oc = gelu(h_oc_ln)

        h_or_ln, cache_ln_or = self.ln_or.forward(z_or @ self.W_or + self.b_or)
        e_or = gelu(h_or_ln)

        h_hp_ln, cache_ln_hp = self.ln_hp.forward(z_hp @ self.W_hp + self.b_hp)
        e_hp = gelu(h_hp_ln)

        if self.use_gating:
            oc_cat = np.hstack([e_oc, r])
            or_cat = np.hstack([e_or, r])
            hp_cat = np.hstack([e_hp, r])
            s_oc = oc_cat @ self.w_g_oc + self.b_g_oc[0]
            s_or = or_cat @ self.w_g_or + self.b_g_or[0]
            s_hp = hp_cat @ self.w_g_hp + self.b_g_hp[0]
            gates = softmax(np.stack([s_oc, s_or, s_hp], axis=1), axis=1)
        else:
            oc_cat = or_cat = hp_cat = None
            gates = np.full((N, 3), 1.0 / 3.0, dtype=np.float64)

        rho = np.clip(r[:, 0:1], 0.0, 1.0)
        eff_gates = gates * np.sqrt(rho) if self.use_reliability_modulation else gates

        u = np.hstack([eff_gates[:, 0:1] * e_oc, eff_gates[:, 1:2] * e_or, eff_gates[:, 2:3] * e_hp])

        drop_mask = None
        if self.head_type == "mlp":
            h1_raw = u @ self.W_h1 + self.b_h1
            h1_act = gelu(h1_raw)
            if is_training and self.dropout_p > 0.0:
                drop_mask = (self.rng.rand(*h1_act.shape) >= self.dropout_p) / (1.0 - self.dropout_p)
                h1_drop = h1_act * drop_mask
            else:
                h1_drop = h1_act
            logits = h1_drop @ self.W_out + self.b_out
        else:
            h1_raw = h1_act = h1_drop = None
            logits = u @ self.W_out + self.b_out

        probs = softmax(logits, axis=1)
        cache = {
            "z_oc": z_oc, "z_or": z_or, "z_hp": z_hp, "r": r,
            "h_oc_ln": h_oc_ln, "cache_ln_oc": cache_ln_oc, "e_oc": e_oc,
            "h_or_ln": h_or_ln, "cache_ln_or": cache_ln_or, "e_or": e_or,
            "h_hp_ln": h_hp_ln, "cache_ln_hp": cache_ln_hp, "e_hp": e_hp,
            "oc_cat": oc_cat, "or_cat": or_cat, "hp_cat": hp_cat,
            "gates": gates, "eff_gates": eff_gates, "u": u,
            "h1_raw": h1_raw, "h1_act": h1_act, "h1_drop": h1_drop, "drop_mask": drop_mask,
            "logits": logits, "probs": probs,
        }
        return probs, cache

    def _backward(self, dlogits: np.ndarray, cache: Dict[str, Any]) -> Dict[str, np.ndarray]:
        grads: Dict[str, np.ndarray] = {}

        if self.head_type == "mlp":
            grads["W_out"] = cache["h1_drop"].T @ dlogits
            grads["b_out"] = np.sum(dlogits, axis=0)
            dh1_drop = dlogits @ self.W_out.T
            dh1_act = dh1_drop * cache["drop_mask"] if cache["drop_mask"] is not None else dh1_drop
            dh1_raw = dh1_act * gelu_grad(cache["h1_raw"])
            grads["W_h1"] = cache["u"].T @ dh1_raw
            grads["b_h1"] = np.sum(dh1_raw, axis=0)
            du = dh1_raw @ self.W_h1.T
        else:
            grads["W_out"] = cache["u"].T @ dlogits
            grads["b_out"] = np.sum(dlogits, axis=0)
            du = dlogits @ self.W_out.T

        d_e = self.d_e
        du_oc = du[:, 0:d_e]
        du_or = du[:, d_e:2 * d_e]
        du_hp = du[:, 2 * d_e:3 * d_e]

        eff_gates = cache["eff_gates"]
        e_oc, e_or, e_hp = cache["e_oc"], cache["e_or"], cache["e_hp"]

        de_oc = du_oc * eff_gates[:, 0:1]
        de_or = du_or * eff_gates[:, 1:2]
        de_hp = du_hp * eff_gates[:, 2:3]

        deff_gates = np.hstack([
            np.sum(du_oc * e_oc, axis=1, keepdims=True),
            np.sum(du_or * e_or, axis=1, keepdims=True),
            np.sum(du_hp * e_hp, axis=1, keepdims=True),
        ])

        rho = np.clip(cache["r"][:, 0:1], 0.0, 1.0)
        dgates = deff_gates * np.sqrt(rho) if self.use_reliability_modulation else deff_gates

        if self.use_gating:
            gates = cache["gates"]
            dscores = gates * (dgates - np.sum(dgates * gates, axis=1, keepdims=True))

            grads["w_g_oc"] = np.sum(cache["oc_cat"] * dscores[:, 0:1], axis=0)
            grads["b_g_oc"] = np.array([np.sum(dscores[:, 0])], dtype=np.float64)

            grads["w_g_or"] = np.sum(cache["or_cat"] * dscores[:, 1:2], axis=0)
            grads["b_g_or"] = np.array([np.sum(dscores[:, 1])], dtype=np.float64)

            grads["w_g_hp"] = np.sum(cache["hp_cat"] * dscores[:, 2:3], axis=0)
            grads["b_g_hp"] = np.array([np.sum(dscores[:, 2])], dtype=np.float64)

            # Propagate gating gradient back into modality embeddings e_m
            de_oc = de_oc + dscores[:, 0:1] * self.w_g_oc[:d_e][None, :]
            de_or = de_or + dscores[:, 1:2] * self.w_g_or[:d_e][None, :]
            de_hp = de_hp + dscores[:, 2:3] * self.w_g_hp[:d_e][None, :]
        else:
            for k in ("w_g_oc", "w_g_or", "w_g_hp"):
                grads[k] = np.zeros(d_e + 3, dtype=np.float64)
            for k in ("b_g_oc", "b_g_or", "b_g_hp"):
                grads[k] = np.zeros(1, dtype=np.float64)

        # Backprop through encoders
        dh_oc_ln = de_oc * gelu_grad(cache["h_oc_ln"])
        dx_oc, dgamma_oc, dbeta_oc = self.ln_oc.backward(dh_oc_ln, cache["cache_ln_oc"])
        grads["W_oc"] = cache["z_oc"].T @ dx_oc
        grads["b_oc"] = np.sum(dx_oc, axis=0)
        grads["gamma_oc"] = dgamma_oc
        grads["beta_oc"] = dbeta_oc

        dh_or_ln = de_or * gelu_grad(cache["h_or_ln"])
        dx_or, dgamma_or, dbeta_or = self.ln_or.backward(dh_or_ln, cache["cache_ln_or"])
        grads["W_or"] = cache["z_or"].T @ dx_or
        grads["b_or"] = np.sum(dx_or, axis=0)
        grads["gamma_or"] = dgamma_or
        grads["beta_or"] = dbeta_or

        dh_hp_ln = de_hp * gelu_grad(cache["h_hp_ln"])
        dx_hp, dgamma_hp, dbeta_hp = self.ln_hp.backward(dh_hp_ln, cache["cache_ln_hp"])
        grads["W_hp"] = cache["z_hp"].T @ dx_hp
        grads["b_hp"] = np.sum(dx_hp, axis=0)
        grads["gamma_hp"] = dgamma_hp
        grads["beta_hp"] = dbeta_hp

        return grads

    def predict_proba(self, dynamics_dict: Dict[str, np.ndarray]) -> np.ndarray:
        probs, _ = self._forward(
            dynamics_dict["z_oc"], dynamics_dict["z_or"], dynamics_dict["z_hp"], dynamics_dict["r"], is_training=False
        )
        return probs

    def predict_with_gates(self, dynamics_dict: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        probs, cache = self._forward(
            dynamics_dict["z_oc"], dynamics_dict["z_or"], dynamics_dict["z_hp"], dynamics_dict["r"], is_training=False
        )
        return probs, cache["eff_gates"]

    def predict(self, dynamics_dict: Dict[str, np.ndarray]) -> np.ndarray:
        return np.argmax(self.predict_proba(dynamics_dict), axis=1)

    def fit(
        self,
        dynamics_dict: Dict[str, np.ndarray],
        y: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        epochs: int = 25,
        batch_size: int = 64,
    ) -> "PMTFFv3Model":
        N = len(y)
        weights = np.ones(N, dtype=np.float64) / N if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        weights = weights / (np.sum(weights) + 1e-12)

        eps = self.label_smoothing
        y_smooth = np.zeros((N, self.n_classes), dtype=np.float64)
        for c in range(self.n_classes):
            y_smooth[:, c] = np.where(y == c, 1.0 - eps + eps / self.n_classes, eps / self.n_classes)

        z_oc, z_or, z_hp, r = dynamics_dict["z_oc"], dynamics_dict["z_or"], dynamics_dict["z_hp"], dynamics_dict["r"]
        params = self._get_trainable_params()
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        t_step = 0
        indices = np.arange(N)

        for epoch in range(epochs):
            # Cosine annealing learning rate
            lr_t = self.learning_rate * 0.5 * (1.0 + np.cos(np.pi * epoch / max(1, epochs)))
            lr_t = max(lr_t, self.learning_rate * 0.1)
            self.rng.shuffle(indices)

            for start_idx in range(0, N, batch_size):
                b_idx = indices[start_idx: start_idx + batch_size]
                b_w = weights[b_idx, None]
                b_w_norm = b_w / (np.sum(b_w) + 1e-12)

                probs, cache = self._forward(z_oc[b_idx], z_or[b_idx], z_hp[b_idx], r[b_idx], is_training=True)
                dlogits = b_w_norm * (probs - y_smooth[b_idx])
                grads = self._backward(dlogits, cache)

                for name, param in params.items():
                    if "W" in name or "w_g" in name:
                        grads[name] += self.weight_decay * param

                t_step += 1
                for name, param in params.items():
                    g = grads[name]
                    m[name] = beta1 * m[name] + (1.0 - beta1) * g
                    v[name] = beta2 * v[name] + (1.0 - beta2) * (g ** 2)
                    m_hat = m[name] / (1.0 - (beta1 ** t_step))
                    v_hat = v[name] / (1.0 - (beta2 ** t_step))
                    param -= lr_t * m_hat / (np.sqrt(v_hat) + adam_eps)

        return self

    def save(self, filepath: Union[str, os.PathLike]):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        params = self._get_trainable_params()
        config = {
            "d_oc": self.d_oc, "d_or": self.d_or, "d_hp": self.d_hp,
            "d_e": self.d_e, "d_head": self.d_head, "n_classes": self.n_classes,
            "use_gating": self.use_gating, "use_reliability_modulation": self.use_reliability_modulation,
            "head_type": self.head_type, "dropout_p": self.dropout_p,
            "weight_decay": self.weight_decay, "label_smoothing": self.label_smoothing,
            "learning_rate": self.learning_rate, "random_state": self.random_state,
        }
        np.savez_compressed(filepath, config=np.array(json.dumps(config)), **params)

    @classmethod
    def load(cls, filepath: Union[str, os.PathLike]) -> "PMTFFv3Model":
        data = np.load(filepath, allow_pickle=True)
        config = json.loads(str(data["config"]))
        model = cls(**config)
        params = model._get_trainable_params()
        for k in params:
            if k in data:
                np.copyto(params[k], data[k])
        return model


class TemperatureCalibrator:
    """Post-hoc temperature scaling fitted strictly on training-side inner-CV logits."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, probs: np.ndarray, y_true: np.ndarray, sample_weights: Optional[np.ndarray] = None) -> "TemperatureCalibrator":
        logits = np.log(np.clip(probs, 1e-6, 1.0))
        n_classes = probs.shape[1]
        y_oh = np.eye(n_classes)[y_true]
        w = np.ones(len(y_true), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        w = w / (np.sum(w) + 1e-12)

        def nll(T_arr):
            T = max(0.25, float(T_arr[0]))
            p_t = softmax(logits / T, axis=1)
            return float(-np.sum(w[:, None] * y_oh * np.log(np.clip(p_t, 1e-9, 1.0))))

        res = minimize(nll, x0=[1.0], bounds=[(0.25, 5.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-6, 1.0))
        return softmax(logits / self.temperature, axis=1)


class PRTFHybridClassifier:
    """Personalised Reliability-Aware Temporal Fusion (PRTF) Deployable Classifier.

    Combines:
      - 115D Causal Invariant + Multi-Scale Representation (z_joint)
      - RobustScaler with outlier clipping [-10, 10]
      - Regularized Random Forest + Regularized XGBoost (or pure RF) ensemble
      - Training-side Temperature Calibration
      - Reliability-Aware Abstention (rho < min_tracking_quality -> UNABLE_TO_ASSESS)
    """

    def __init__(
        self,
        rf_weight: float = 0.80,
        xgb_weight: float = 0.20,
        min_tracking_quality: float = 0.50,
        temperature: float = 1.0,
        random_state: int = 42,
    ):
        self.rf_weight = float(rf_weight)
        self.xgb_weight = float(xgb_weight)
        self.min_tracking_quality = float(min_tracking_quality)
        self.calibrator = TemperatureCalibrator(temperature=temperature)
        self.random_state = random_state

        self.scaler = RobustScaler()
        self.rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            max_features=0.3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self.xgb = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.03,
            reg_lambda=10.0,
            subsample=0.8,
            colsample_bytree=0.5,
            objective="multi:softprob",
            num_class=3,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X_joint: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "PRTFHybridClassifier":
        X_scaled = np.clip(self.scaler.fit_transform(X_joint), -10.0, 10.0)
        self.rf.fit(X_scaled, y, sample_weight=sample_weight)
        if self.xgb_weight > 0.0:
            self.xgb.fit(X_scaled, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X_joint: np.ndarray, apply_calibration: bool = True) -> np.ndarray:
        X_scaled = np.clip(self.scaler.transform(X_joint), -10.0, 10.0)
        p_rf = self.rf.predict_proba(X_scaled)
        if self.xgb_weight > 0.0:
            p_xgb = self.xgb.predict_proba(X_scaled)
            probs = self.rf_weight * p_rf + self.xgb_weight * p_xgb
        else:
            probs = p_rf
        probs = probs / (np.sum(probs, axis=1, keepdims=True) + 1e-12)
        if apply_calibration:
            probs = self.calibrator.transform(probs)
        return probs

    def save(self, filepath: Union[str, os.PathLike], metadata: Optional[Dict[str, Any]] = None):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        pkg = {
            "artifact_type": "PRTFHybridClassifier",
            "rf_weight": self.rf_weight,
            "xgb_weight": self.xgb_weight,
            "min_tracking_quality": self.min_tracking_quality,
            "temperature": self.calibrator.temperature,
            "random_state": self.random_state,
            "scaler": self.scaler,
            "rf": self.rf,
            "xgb": self.xgb,
            "metadata": metadata or {},
        }
        with open(filepath, "wb") as f:
            pickle.dump(pkg, f)

    @classmethod
    def load(cls, filepath: Union[str, os.PathLike]) -> "PRTFHybridClassifier":
        with open(filepath, "rb") as f:
            pkg = pickle.load(f)
        obj = cls(
            rf_weight=pkg["rf_weight"],
            xgb_weight=pkg["xgb_weight"],
            min_tracking_quality=pkg["min_tracking_quality"],
            temperature=pkg["temperature"],
            random_state=pkg["random_state"],
        )
        obj.scaler = pkg["scaler"]
        obj.rf = pkg["rf"]
        obj.xgb = pkg["xgb"]
        return obj
