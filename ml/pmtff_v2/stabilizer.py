"""Temporal Prediction Stabilisation for PMTFF v2.

Implements causal, low-latency prediction smoothing and two-stage state hysteresis:
  1. Causal Exponential Smoothing: s_i = beta * s_{i-1} + (1 - beta) * p_i  (beta = 0.45)
  2. Two-Stage State Hysteresis to prevent alarm flickering:
       - Alert (0): s_alert > 0.45
       - Low Vigilance (1): s_low > 0.40
       - Drowsy (2): s_drowsy > 0.45 for >= 2 consecutive windows, OR instantaneous critical p_drowsy > 0.75

CRITICAL INTEGRITY REQUIREMENT:
  The temporal stabilizer maintains causal internal state that MUST be reset
  at every session or video boundary via reset(). State must never leak across sessions.
"""

from typing import Dict, Any, Optional, Tuple, List, Union
import numpy as np


class TemporalStabilizer:
    """Causal exponential smoothing and state hysteresis filter for driver drowsiness monitoring."""

    def __init__(
        self,
        beta: float = 0.45,
        persist_k: int = 2,
        alert_thresh: float = 0.45,
        low_thresh: float = 0.40,
        drowsy_thresh: float = 0.45,
        critical_drowsy: float = 0.75,
    ):
        self.beta = float(beta)
        self.persist_k = int(persist_k)
        self.alert_thresh = float(alert_thresh)
        self.low_thresh = float(low_thresh)
        self.drowsy_thresh = float(drowsy_thresh)
        self.critical_drowsy = float(critical_drowsy)

        # Internal state
        self.smoothed_prob: Optional[np.ndarray] = None
        self.current_state: Optional[int] = None
        self.drowsy_persist_count: int = 0
        self.step_count: int = 0

    def reset(self):
        """Reset internal temporal state at session/video boundaries."""
        self.smoothed_prob = None
        self.current_state = None
        self.drowsy_persist_count = 0
        self.step_count = 0

    def update(self, raw_probs: np.ndarray) -> Tuple[np.ndarray, int]:
        """Process one window prediction causally.

        Args:
            raw_probs: (3,) array of predicted class probabilities [Alert, Low Vigilance, Drowsy].

        Returns:
            Tuple of:
              - smoothed_prob: (3,) smoothed class probability distribution
              - state: integer state (0=Alert, 1=Low Vigilance, 2=Drowsy)
        """
        raw_p = np.asarray(raw_probs, dtype=np.float64)
        if raw_p.ndim != 1 or len(raw_p) != 3:
            raise ValueError(f"Expected 3-element probability vector, got {raw_p.shape}")

        self.step_count += 1

        # 1. Causal Exponential Smoothing
        if self.smoothed_prob is None:
            self.smoothed_prob = raw_p.copy()
        else:
            self.smoothed_prob = self.beta * self.smoothed_prob + (1.0 - self.beta) * raw_p

        # Re-normalize just in case
        prob_sum = np.sum(self.smoothed_prob)
        if prob_sum > 0:
            s_prob = self.smoothed_prob / prob_sum
        else:
            s_prob = np.full(3, 1.0 / 3.0)
        self.smoothed_prob = s_prob

        # 2. State Hysteresis Decision
        # Immediate critical drowsy override
        if raw_p[2] >= self.critical_drowsy:
            decision = 2
            self.drowsy_persist_count = self.persist_k
        # Persistent drowsy threshold
        elif s_prob[2] >= self.drowsy_thresh:
            self.drowsy_persist_count += 1
            if self.drowsy_persist_count >= self.persist_k:
                decision = 2
            else:
                # Still persisting; remain in current state or default to low vigilance
                decision = self.current_state if self.current_state is not None else 1
        else:
            self.drowsy_persist_count = 0
            if s_prob[1] >= self.low_thresh and s_prob[1] >= s_prob[0]:
                decision = 1
            elif s_prob[0] >= self.alert_thresh:
                decision = 0
            else:
                decision = int(np.argmax(s_prob))

        self.current_state = decision
        return s_prob.copy(), decision

    def filter_sequence(self, probs_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply causal stabilization to a full sequence of window predictions for one session.

        Guarantees that state is reset at the start of the sequence.

        Args:
            probs_seq: (N, 3) matrix of window probabilities.

        Returns:
            Tuple of:
              - smoothed_matrix: (N, 3) smoothed probabilities
              - states: (N,) discrete predicted states
        """
        self.reset()
        N = probs_seq.shape[0]
        smoothed_matrix = np.zeros((N, 3), dtype=np.float64)
        states = np.zeros(N, dtype=np.int64)

        for i in range(N):
            s_p, st = self.update(probs_seq[i])
            smoothed_matrix[i] = s_p
            states[i] = st

        return smoothed_matrix, states

    @staticmethod
    def aggregate_session(smoothed_matrix: np.ndarray) -> int:
        """Aggregate window-level smoothed probabilities into session prediction."""
        mean_p = np.mean(smoothed_matrix, axis=0)
        return int(np.argmax(mean_p))
