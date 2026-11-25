"""PMTFF v2 Model Architecture (Learned Multi-Modal Gated Bottleneck Network).

A lightweight, scientifically grounded neural model written in pure vectorized NumPy & SciPy:
  - Modality Encoders: Ocular (32D), Oral (32D), Head-Pose (32D) with LayerNorm & GELU.
  - Context-Dependent Learned Gating with Global Tracking-Reliability Conditioning (rho, eta).
  - Reliability Fallback Modulation (sqrt(rho) attenuation).
  - Compact Bottleneck Classification Head (96 -> 32 -> 3) with GELU and Dropout.
  - Video-Balanced Smoothed Cross-Entropy Loss with L2 Weight Decay.
  - Vectorized Adam / L-BFGS optimization with complete reproducibility.
"""

from typing import Dict, Any, Optional, Tuple, Union
import os
import json
import numpy as np
from scipy.special import erf, softmax


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit activation."""
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """Analytical derivative of GELU activation."""
    cdf = 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * (x ** 2)) / np.sqrt(2.0 * np.pi)
    return cdf + x * pdf


class LayerNorm1D:
    """1D Layer Normalization for feature vectors."""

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
        cache = (x, x_norm, mean, var, std)
        return out, cache

    def backward(self, dout: np.ndarray, cache: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, x_norm, mean, var, std = cache
        N, D = x.shape
        dgamma = np.sum(dout * x_norm, axis=0)
        dbeta = np.sum(dout, axis=0)
        dx_norm = dout * self.gamma
        dvar = np.sum(dx_norm * (x - mean) * -0.5 * (var + self.eps) ** (-1.5), axis=-1, keepdims=True)
        dmean = np.sum(dx_norm * -1.0 / std, axis=-1, keepdims=True) + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
        dx = dx_norm / std + dvar * 2.0 * (x - mean) / D + dmean / D
        return dx, dgamma, dbeta


class PMTFFv2Model:
    """Personalised Multi-Scale Temporal Feature Fusion (PMTFF v2) Classifier."""

    def __init__(
        self,
        d_oc: int = 50,
        d_or: int = 30,
        d_hp: int = 100,
        d_e: int = 32,
        d_head: int = 32,
        n_classes: int = 3,
        use_gating: bool = True,
        use_reliability_modulation: bool = True,
        head_type: str = "mlp",  # 'mlp' or 'linear'
        dropout_p: float = 0.25,
        weight_decay: float = 1e-4,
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
        """He-normal initialization for layers."""
        d_e = self.d_e

        # Encoders
        self.W_oc = self.rng.randn(self.d_oc, d_e) * np.sqrt(2.0 / self.d_oc)
        self.b_oc = np.zeros(d_e)
        self.ln_oc = LayerNorm1D(d_e)

        self.W_or = self.rng.randn(self.d_or, d_e) * np.sqrt(2.0 / self.d_or)
        self.b_or = np.zeros(d_e)
        self.ln_or = LayerNorm1D(d_e)

        self.W_hp = self.rng.randn(self.d_hp, d_e) * np.sqrt(2.0 / self.d_hp)
        self.b_hp = np.zeros(d_e)
        self.ln_hp = LayerNorm1D(d_e)

        # Gating module: inputs [e_m || r] (32 + 3 = 35)
        d_gate_in = d_e + 3
        self.w_g_oc = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_oc = 0.0
        self.w_g_or = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_or = 0.0
        self.w_g_hp = self.rng.randn(d_gate_in) * np.sqrt(2.0 / d_gate_in)
        self.b_g_hp = 0.0

        # Classification Head
        d_fused = d_e * 3  # 96
        if self.head_type == "mlp":
            self.W_h1 = self.rng.randn(d_fused, self.d_head) * np.sqrt(2.0 / d_fused)
            self.b_h1 = np.zeros(self.d_head)
            self.W_out = self.rng.randn(self.d_head, self.n_classes) * np.sqrt(2.0 / self.d_head)
            self.b_out = np.zeros(self.n_classes)
        else:  # Linear head
            self.W_out = self.rng.randn(d_fused, self.n_classes) * np.sqrt(2.0 / d_fused)
            self.b_out = np.zeros(self.n_classes)
            self.W_h1 = None
            self.b_h1 = None

    def count_parameters(self) -> Dict[str, int]:
        """Return parameter breakdown."""
        enc_oc = self.d_oc * self.d_e + self.d_e + 2 * self.d_e
        enc_or = self.d_or * self.d_e + self.d_e + 2 * self.d_e
        enc_hp = self.d_hp * self.d_e + self.d_e + 2 * self.d_e
        gating = 3 * (self.d_e + 3 + 1)

        d_fused = self.d_e * 3
        if self.head_type == "mlp":
            head = (d_fused * self.d_head + self.d_head) + (self.d_head * self.n_classes + self.n_classes)
        else:
            head = d_fused * self.n_classes + self.n_classes

        total = enc_oc + enc_or + enc_hp + gating + head
        return {
            "encoders": enc_oc + enc_or + enc_hp,
            "gating": gating,
            "head": head,
            "total": total,
        }

    def _forward(
        self,
        z_oc: np.ndarray,
        z_or: np.ndarray,
        z_hp: np.ndarray,
        r: np.ndarray,
        is_training: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass through PMTFF v2."""
        N = z_oc.shape[0]

        # 1. Encoders
        h_oc_raw = z_oc @ self.W_oc + self.b_oc
        h_oc_ln, cache_ln_oc = self.ln_oc.forward(h_oc_raw)
        e_oc = gelu(h_oc_ln)

        h_or_raw = z_or @ self.W_or + self.b_or
        h_or_ln, cache_ln_or = self.ln_or.forward(h_or_raw)
        e_or = gelu(h_or_ln)

        h_hp_raw = z_hp @ self.W_hp + self.b_hp
        h_hp_ln, cache_ln_hp = self.ln_hp.forward(h_hp_raw)
        e_hp = gelu(h_hp_ln)

        # 2. Gating Module
        if self.use_gating:
            oc_cat = np.hstack([e_oc, r])
            or_cat = np.hstack([e_or, r])
            hp_cat = np.hstack([e_hp, r])

            s_oc = oc_cat @ self.w_g_oc + self.b_g_oc
            s_or = oc_cat @ self.w_g_or + self.b_g_or
            s_hp = oc_cat @ self.w_g_hp + self.b_g_hp

            scores = np.stack([s_oc, s_or, s_hp], axis=1)  # (N, 3)
            gates = softmax(scores, axis=1)  # (N, 3)
        else:
            gates = np.full((N, 3), 1.0 / 3.0, dtype=np.float64)

        # 3. Reliability Fallback Modulation
        rho = np.clip(r[:, 0:1], 0.0, 1.0)
        if self.use_reliability_modulation:
            mod_factor = np.sqrt(rho)
            eff_gates = gates * mod_factor  # (N, 3)
        else:
            eff_gates = gates

        # 4. Fused Representation
        g_oc = eff_gates[:, 0:1]
        g_or = eff_gates[:, 1:2]
        g_hp = eff_gates[:, 2:3]

        u = np.hstack([g_oc * e_oc, g_or * e_or, g_hp * e_hp])  # (N, 96)

        # 5. Classification Head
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
            h1_raw, h1_act, h1_drop = None, None, None
            logits = u @ self.W_out + self.b_out

        probs = softmax(logits, axis=1)

        cache = {
            "z_oc": z_oc, "z_or": z_or, "z_hp": z_hp, "r": r,
            "h_oc_raw": h_oc_raw, "h_oc_ln": h_oc_ln, "cache_ln_oc": cache_ln_oc, "e_oc": e_oc,
            "h_or_raw": h_or_raw, "h_or_ln": h_or_ln, "cache_ln_or": cache_ln_or, "e_or": e_or,
            "h_hp_raw": h_hp_raw, "h_hp_ln": h_hp_ln, "cache_ln_hp": cache_ln_hp, "e_hp": e_hp,
            "gates": gates, "eff_gates": eff_gates, "u": u,
            "h1_raw": h1_raw, "h1_act": h1_act, "h1_drop": h1_drop, "drop_mask": drop_mask,
            "logits": logits, "probs": probs,
        }
        return probs, cache

    def predict_proba(self, dynamics_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Generate predicted class probabilities (N, 3)."""
        probs, _ = self._forward(
            dynamics_dict["z_oc"],
            dynamics_dict["z_or"],
            dynamics_dict["z_hp"],
            dynamics_dict["r"],
            is_training=False,
        )
        return probs

    def predict(self, dynamics_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Generate discrete class predictions (N,)."""
        probs = self.predict_proba(dynamics_dict)
        return np.argmax(probs, axis=1)

    def fit(
        self,
        dynamics_dict: Dict[str, np.ndarray],
        y: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        epochs: int = 40,
        batch_size: int = 64,
        verbose: bool = False,
    ) -> "PMTFFv2Model":
        """Train PMTFF v2 using vectorized Adam optimization with video-balanced weights."""
        N = len(y)
        if sample_weights is None:
            weights = np.ones(N, dtype=np.float64) / N
        else:
            weights = np.asarray(sample_weights, dtype=np.float64)
            weights = weights / np.sum(weights)

        # Label smoothing
        eps = self.label_smoothing
        y_smooth = np.zeros((N, self.n_classes), dtype=np.float64)
        for c in range(self.n_classes):
            y_smooth[:, c] = np.where(y == c, 1.0 - eps + eps / self.n_classes, eps / self.n_classes)

        z_oc = dynamics_dict["z_oc"]
        z_or = dynamics_dict["z_or"]
        z_hp = dynamics_dict["z_hp"]
        r = dynamics_dict["r"]

        # Adam state accumulators
        params = self._get_trainable_params()
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2 = 0.9, 0.999
        adam_eps = 1e-8
        t_step = 0

        indices = np.arange(N)

        for epoch in range(epochs):
            self.rng.shuffle(indices)

            for start_idx in range(0, N, batch_size):
                b_idx = indices[start_idx : start_idx + batch_size]
                b_N = len(b_idx)
                b_w = weights[b_idx, None]
                b_w_sum = np.sum(b_w)
                b_w_norm = b_w / (b_w_sum + 1e-8)

                # Forward
                probs, cache = self._forward(
                    z_oc[b_idx], z_or[b_idx], z_hp[b_idx], r[b_idx], is_training=True
                )

                # Cross-entropy gradient
                # dL/dlogits = b_w_norm * (probs - y_smooth)
                dlogits = b_w_norm * (probs - y_smooth[b_idx])  # (b_N, 3)

                # Backward pass
                grads = self._backward(dlogits, cache)

                # L2 Weight Decay
                for name, param in params.items():
                    if "W" in name or "w_g" in name:
                        grads[name] += self.weight_decay * param

                # Adam step
                t_step += 1
                for name, param in params.items():
                    g = grads[name]
                    m[name] = beta1 * m[name] + (1.0 - beta1) * g
                    v[name] = beta2 * v[name] + (1.0 - beta2) * (g ** 2)

                    m_hat = m[name] / (1.0 - (beta1 ** t_step))
                    v_hat = v[name] / (1.0 - (beta2 ** t_step))

                    param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + adam_eps)

        return self

    def _get_trainable_params(self) -> Dict[str, np.ndarray]:
        params = {
            "W_oc": self.W_oc, "b_oc": self.b_oc,
            "gamma_oc": self.ln_oc.gamma, "beta_oc": self.ln_oc.beta,
            "W_or": self.W_or, "b_or": self.b_or,
            "gamma_or": self.ln_or.gamma, "beta_or": self.ln_or.beta,
            "W_hp": self.W_hp, "b_hp": self.b_hp,
            "gamma_hp": self.ln_hp.gamma, "beta_hp": self.ln_hp.beta,
            "w_g_oc": self.w_g_oc,
            "w_g_or": self.w_g_or,
            "w_g_hp": self.w_g_hp,
            "W_out": self.W_out, "b_out": self.b_out,
        }
        if self.head_type == "mlp":
            params["W_h1"] = self.W_h1
            params["b_h1"] = self.b_h1
        return params

    def _backward(self, dlogits: np.ndarray, cache: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Vectorized analytical backpropagation."""
        grads = {}

        if self.head_type == "mlp":
            # dlogits: (N, 3)
            # logits = h1_drop @ W_out + b_out
            h1_drop = cache["h1_drop"]
            grads["W_out"] = h1_drop.T @ dlogits
            grads["b_out"] = np.sum(dlogits, axis=0)

            dh1_drop = dlogits @ self.W_out.T
            if cache["drop_mask"] is not None:
                dh1_act = dh1_drop * cache["drop_mask"]
            else:
                dh1_act = dh1_drop

            dh1_raw = dh1_act * gelu_grad(cache["h1_raw"])
            grads["W_h1"] = cache["u"].T @ dh1_raw
            grads["b_h1"] = np.sum(dh1_raw, axis=0)

            du = dh1_raw @ self.W_h1.T
        else:
            grads["W_out"] = cache["u"].T @ dlogits
            grads["b_out"] = np.sum(dlogits, axis=0)
            du = dlogits @ self.W_out.T

        # du: (N, 96) -> splits into oc, or, hp representations
        d_e = self.d_e
        du_oc = du[:, 0:d_e]
        du_or = du[:, d_e:2 * d_e]
        du_hp = du[:, 2 * d_e:3 * d_e]

        eff_gates = cache["eff_gates"]
        e_oc = cache["e_oc"]
        e_or = cache["e_or"]
        e_hp = cache["e_hp"]

        # Backprop through gating product u = eff_gates * e
        de_oc = du_oc * eff_gates[:, 0:1]
        de_or = du_or * eff_gates[:, 1:2]
        de_hp = du_hp * eff_gates[:, 2:3]

        deff_g_oc = np.sum(du_oc * e_oc, axis=1, keepdims=True)
        deff_g_or = np.sum(du_or * e_or, axis=1, keepdims=True)
        deff_g_hp = np.sum(du_hp * e_hp, axis=1, keepdims=True)

        deff_gates = np.hstack([deff_g_oc, deff_g_or, deff_g_hp])  # (N, 3)

        # Reliability modulation backprop
        r = cache["r"]
        rho = np.clip(r[:, 0:1], 0.0, 1.0)
        if self.use_reliability_modulation:
            mod_factor = np.sqrt(rho)
            dgates = deff_gates * mod_factor
        else:
            dgates = deff_gates

        # Softmax backprop for gating
        if self.use_gating:
            gates = cache["gates"]
            dscores = gates * (dgates - np.sum(dgates * gates, axis=1, keepdims=True))

            oc_cat = np.hstack([e_oc, r])
            or_cat = np.hstack([e_or, r])
            hp_cat = np.hstack([e_hp, r])

            grads["w_g_oc"] = np.sum(oc_cat * dscores[:, 0:1], axis=0)
            grads["w_g_or"] = np.sum(or_cat * dscores[:, 1:2], axis=0)
            grads["w_g_hp"] = np.sum(hp_cat * dscores[:, 2:3], axis=0)
        else:
            grads["w_g_oc"] = np.zeros_like(self.w_g_oc)
            grads["w_g_or"] = np.zeros_like(self.w_g_or)
            grads["w_g_hp"] = np.zeros_like(self.w_g_hp)

        # Backprop through encoders: GELU -> LayerNorm -> Linear
        # Ocular
        dh_oc_ln = de_oc * gelu_grad(cache["h_oc_ln"])
        dx_oc, dgamma_oc, dbeta_oc = self.ln_oc.backward(dh_oc_ln, cache["cache_ln_oc"])
        grads["W_oc"] = cache["z_oc"].T @ dx_oc
        grads["b_oc"] = np.sum(dx_oc, axis=0)
        grads["gamma_oc"] = dgamma_oc
        grads["beta_oc"] = dbeta_oc

        # Oral
        dh_or_ln = de_or * gelu_grad(cache["h_or_ln"])
        dx_or, dgamma_or, dbeta_or = self.ln_or.backward(dh_or_ln, cache["cache_ln_or"])
        grads["W_or"] = cache["z_or"].T @ dx_or
        grads["b_or"] = np.sum(dx_or, axis=0)
        grads["gamma_or"] = dgamma_or
        grads["beta_or"] = dbeta_or

        # Head Pose
        dh_hp_ln = de_hp * gelu_grad(cache["h_hp_ln"])
        dx_hp, dgamma_hp, dbeta_hp = self.ln_hp.backward(dh_hp_ln, cache["cache_ln_hp"])
        grads["W_hp"] = cache["z_hp"].T @ dx_hp
        grads["b_hp"] = np.sum(dx_hp, axis=0)
        grads["gamma_hp"] = dgamma_hp
        grads["beta_hp"] = dbeta_hp

        return grads

    def save(self, filepath: Union[str, os.PathLike]):
        """Persist model weights and hyperparams to NPZ file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        params = self._get_trainable_params()
        config = {
            "d_oc": self.d_oc, "d_or": self.d_or, "d_hp": self.d_hp,
            "d_e": self.d_e, "d_head": self.d_head, "n_classes": self.n_classes,
            "use_gating": self.use_gating,
            "use_reliability_modulation": self.use_reliability_modulation,
            "head_type": self.head_type,
            "dropout_p": self.dropout_p,
            "weight_decay": self.weight_decay,
            "label_smoothing": self.label_smoothing,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
        }
        np.savez_compressed(filepath, config=np.array(json.dumps(config)), **params)

    @classmethod
    def load(cls, filepath: Union[str, os.PathLike]) -> "PMTFFv2Model":
        """Load model from NPZ file."""
        data = np.load(filepath, allow_pickle=True)
        config = json.loads(str(data["config"]))
        model = cls(**config)
        params = model._get_trainable_params()
        for k in params:
            if k in data:
                np.copyto(params[k], data[k])
        return model
