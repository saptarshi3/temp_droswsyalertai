# DrowsyAlert-AI Project Status

**Last Updated:** November 26, 2026  
**Status:** Phase 4 Complete (Research Audit, Baseline Reconciliation, Causal V3/V4 Optimisation & Core Integration; 60/60 Tests Passing)

---

## 1. Project Phase Tracker

| Phase | Description | Status | Deliverables & Verified Metrics |
| :--- | :--- | :---: | :--- |
| **Phase 1–2** | Initial Dataset Audit, 15 FPS Pilot & Preliminary PMTFF v1 | Completed / Audited | Audited Fold 1; quarantined 120s-capped extraction in `dataset/processed/`. |
| **Phase 3.1–3.4** | Full-Duration Recovery & Fold 1+2 Baselines | Completed | 24 participants, 72 videos, 1,440 complete 30s windows (`dataset/processed/v3_fold1_fold2/`). Verified 24-fold LOSO RF B0 baseline (Window Macro F1: **0.4388**, Video Acc: **48.61%**). |
| **Phase 3.5–3.7** | PMTFF v2, Backend Stabilisation & Live Integration | Completed / Audited | Stabilized `detector.py`, `app.py`, `cli.py`, built `ml/inference_engine.py`. |
| **Phase 4** | **ML Research Audit, Custom Algorithm Optimisation & Generalisation** | **Completed** | Reconciled B0 discrepancy (`0.4388` raw vs `0.4483` stabilized; rejected unsubstantiated `65%` claim); diagnosed PMTFF v2 zero-gating (`rho=0`), gating mismatch, and `RQDecomp3x3` pitch wrap-around; engineered 115D causal invariant pipeline (`ml/v4/`); improved 24-fold LOSO Window Macro F1 from **0.4388 to 0.5346** (+9.58 pts; Video Acc **54.17%**, ECE **0.0530** raw / Brier **0.5853** stab); fixed Mode 2 Alert calibration (**0.6309** Macro F1, **66.67%** Video Acc); integrated `causal_rf_v4` + `pmtff_v3` + `UNABLE_TO_ASSESS` gate into core; **60/60 tests passing**. |

---

## 2. Authoritative Phase 4 24-Fold LOSO Benchmarks (1,440 Windows, 72 Videos)

| Model | Scope | Window Macro F1 [95% CI] | Window Bal Acc | Video Acc | Brier | ECE | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0_RF_Baseline_38D** | Mode 1 (3-Class) | 0.4388 [0.3754, 0.5089] | 0.4382 | 48.61% (35/72) | 0.6369 | 0.0616 | Preserved Fallback |
| **B3_CausalDyn_RF_115D** | Mode 1 (3-Class) | **0.5157** [0.4446, 0.5845] | 0.5138 | **54.17%** (39/72) | 0.5900 | **0.0530** | Unstabilized V4 Core |
| **B3_CausalDyn_RF_115D_Stab** | Mode 1 (3-Class) | **0.5346** [0.4528, 0.6108] | **0.5326** | **54.17%** (39/72) | **0.5853** | 0.0667 | **Deployed Primary (`causal_rf_v4`)** |
| **B6_PMTFFv3_RelGated** | Mode 1 (3-Class) | 0.4141 [0.3496, 0.4784] | 0.4364 | 48.61% (35/72) | 0.6234 | 0.0788 | Fixed Research Neural (`pmtff_v3`) |
| **B2_AlertCalibrated_RF_38D_K4** | Mode 2 (Low/Drowsy) | 0.5566 [0.4852, 0.6231] | 0.5587 | 62.50% (30/48) | 0.5272 | 0.0983 | Fixed Mode 2 Baseline |
| **B7_Personalized_Dyn_115D_K4** | Mode 2 (Low/Drowsy) | **0.6309** [0.5343, 0.7197] | **0.6326** | **66.67%** (32/48) | **0.5078** | 0.1007 | Best Calibrated Personalized |

---

## 3. Phase 4 Deliverables

- [`ML_RESEARCH_AUDIT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ML_RESEARCH_AUDIT.md)
- [`BASELINE_RECONCILIATION_REPORT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/BASELINE_RECONCILIATION_REPORT.md)
- [`ALGORITHM_DESIGN_V3.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ALGORITHM_DESIGN_V3.md)
- [`EXPERIMENTAL_RESULTS_V3.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/EXPERIMENTAL_RESULTS_V3.md)
- [`MODEL_DEPLOYMENT_VALIDATION.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/MODEL_DEPLOYMENT_VALIDATION.md)
- [`experiments/v4_phase4_research/`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/v4_phase4_research/) & [`models/v4_phase4/`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/models/v4_phase4/)
