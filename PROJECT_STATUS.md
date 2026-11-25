# DrowsyAlert-AI Project Status

**Last Updated:** November 25, 2026  
**Status:** Completed (ML, Algorithm & Backend Stabilisation Complete; 43/43 Tests Passing)

---

## 1. Project Phase Tracker

| Phase | Description | Status | Deliverables & Verified Metrics |
| :--- | :--- | :---: | :--- |
| **Phase 1** | Initial Dataset Audit (Fold1_part1) | Completed | Participants 01–06 audited; 18 videos; inventory created. |
| **Phase 2.1** | Additional Participant Audit (Fold1_part2) | Completed | Participants 07–12 audited; Fold 1 is 100% complete; updated [`DATASET_REPORT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/DATASET_REPORT.md). |
| **Phase 2.2** | Expandable Architecture & Discovery | Completed | Dynamic path & hierarchy parser (`ml/dataset.py`), SHA-256 duplicate checking. |
| **Phase 2.3** | 15 FPS vs Native FPS Pilot Study | Completed | Discretization artifact analyzed; documented in audit report. |
| **Phase 2.4** | Truncated Feature Extraction (120s Cap) | Audited / Defect Identified | Extracted only 144 windows due to unintended 120s limit; quarantined in `dataset/processed/`. |
| **Phase 2.5** | PMTFF Algorithm Design & Preliminary ML | Audited / Defect Identified | Documented in [`ALGORITHM_DESIGN.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ALGORITHM_DESIGN.md); audit identified out-of-fold calibration profile omission in `ml/pmtff.py`. |
| **Independent Audit** | Critical Research & Pipeline Audit | Completed | Produced [`experiments/independent_audit_report.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/independent_audit_report.md), [`experiments/window_coverage_audit.csv`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/window_coverage_audit.csv), [`experiments/leakage_audit.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/leakage_audit.md), [`experiments/pmtff_ablation_plan.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/pmtff_ablation_plan.md). |
| **Phase 3.1** | Full-Duration Data Recovery | Completed | **Eliminated 120s limit**. Extracted **exactly 704 complete 30-second windows** into `dataset/processed/v2_full/` (97.94% duration coverage). Documented in [`experiments/full_duration_extraction_report.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/full_duration_extraction_report.md). |
| **Phase 3.2** | Full-Dataset Baseline Retraining | Completed | Strict **12-Fold LOSO cross-validation** on 704 windows. Established benchmarks: **Logistic Regression** (Window Macro F1: **0.3694**, Video Acc: **50.00%**), **XGBoost** (Window Macro F1: **0.3586**, Video Acc: **36.11%**), **Random Forest** (Window Macro F1: **0.3410**, Video Acc: **33.33%**). Stored in `experiments/v2_full_baselines/`. |
| **Phase 3.3** | Fold 2 Dataset Expansion & Integration | Completed | Discovered and audited **12 new participants** (`13`–`24`) across `Fold2_part1` and `Fold2_part2`. Extracted 736 complete windows from Fold 2 at 15 FPS. Unified dataset created at `dataset/processed/v3_fold1_fold2/` (**24 participants, 72 videos, 1,440 complete 30s windows**, 0 NaNs, 0 duplicates). Verified via [`tests/test_fold2_expansion.py`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/tests/test_fold2_expansion.py). |
| **Phase 3.4** | Combined Dataset Baseline Evaluation | Completed | Strict **24-Fold LOSO cross-validation** across 1,440 windows with video-balanced weighting. Established benchmarks: **Random Forest** (Window Macro F1: **0.4388**, Video Acc: **48.61%**), **Logistic Regression** (Window Macro F1: **0.4045**, Video Acc: **40.28%**), **XGBoost** (Window Macro F1: **0.3997**, Video Acc: **43.06%**). Output artifacts in `experiments/v3_fold1_fold2_baselines/`. |
| **Phase 3.5** | PMTFF v2 Mathematical Specification | Completed | Authored comprehensive mathematical specification [`ALGORITHM_DESIGN_V2.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ALGORITHM_DESIGN_V2.md) and development blueprint [`experiments/pmtff_v2_development_plan.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/experiments/pmtff_v2_development_plan.md). |
| **Phase 3.6** | ML, Algorithm & Backend Stabilisation | Completed | Remediated mathematical definitions, implemented modular [`ml/pmtff_v2/`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ml/pmtff_v2/) package (9,359 params, vectorized pure NumPy/SciPy), conducted full 24-fold LOSO 9-model ablation study, stabilized `detector.py` (MediaPipe `close()`, division guards, timestamp blinks), updated `app.py` and `cli.py` (`try...finally` lifecycle), implemented `StreamingFeatureAggregator`, and achieved **43/43 passing automated tests**. Detailed in [`STABILITY_AUDIT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/STABILITY_AUDIT.md), [`STABILITY_FIX_REPORT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/STABILITY_FIX_REPORT.md), [`ALGORITHM_VALIDATION_REPORT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ALGORITHM_VALIDATION_REPORT.md), and [`BACKEND_TEST_REPORT.md`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/BACKEND_TEST_REPORT.md). |
| **Phase 3.7** | Live ML Integration & Real-Time Camera Tracking | **Completed** | Built [`ml/inference_engine.py`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/ml/inference_engine.py) (unifying dictionary-wrapped Random Forest baseline and PMTFF v2), connected live 30s streaming window aggregation to ML inference, implemented multi-layer CV tracking overlay (facial contours, eye polylines, iris markers, 3D SolvePnP pose axes, and dual Heuristic/ML HUD), updated Streamlit app ([`app.py`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/app.py)) with sample video fallback and model selection, enhanced CLI ([`cli.py`](file:///C:/Users/sapta/Desktop/college%20proj/DrowsyAlert-AI/cli.py)), and expanded test harness to **51/51 passing tests**. |

---

## 2. Consolidated 24-Fold LOSO Ablation Benchmarks (1,440 Windows, 72 Videos)

| Model / Ablation | Scope | Window Count | Window Macro F1 | Window Acc (%) | Video Macro F1 | Video Acc (%) | Status & Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0_RandomForest** | Mode 1 (3-Class) | 1,440 | 0.4483 | 44.79% | **0.5145** | **51.39%** | **Dependable Production Reference Model** |
| **B1_RobustScaler_MLP** | Mode 1 (3-Class) | 1,440 | 0.3555 | 35.49% | 0.3299 | 33.33% | Baseline Neural Head on flat 38 features |
| **B2_AlertCalibrated_RF** | Mode 2 (Low/Drowsy) | 961 | **0.5260** | **53.59%** | **0.5385** | **54.17%** | **Highest Performing Personalized Model** |
| **M1_Dynamics_Only** | Mode 1 (3-Class) | 1,440 | **0.4677** | **46.67%** | 0.5018 | 50.00% | **Highest Performing Zero-Shot Model** (+1.94% Macro F1 over B0) |
| **M2_ModalityEncoders_Only** | Mode 1 (3-Class) | 1,440 | 0.3346 | 33.33% | 0.2748 | 27.78% | Encoders with fixed equal 1/3 weighting |
| **M3_ReliabilityGating_Only** | Mode 1 (3-Class) | 1,440 | 0.2861 | 32.78% | 0.2878 | 33.33% | Raw features with learned reliability gating |
| **M4_Dynamics_GatedFusion** | Mode 1 (3-Class) | 1,440 | 0.3637 | 36.18% | 0.3468 | 34.72% | Dynamics + Gating (without $\sqrt{\rho}$ fallback) |
| **M5_Full_PMTFFv2_Mode1** | Mode 1 (3-Class) | 1,440 | 0.3265 | 33.26% | 0.3276 | 33.33% | Full PMTFF v2 End-to-End Zero-Shot Neural Model |
| **M6_Full_PMTFFv2_Mode2** | Mode 2 (Low/Drowsy) | 961 | 0.4072 | 35.59% | 0.4058 | 35.42% | Full PMTFF v2 End-to-End Alert-Calibrated Neural Model |

---

## 3. Key Engineering & Scientific Conclusions

1. **Production Reference Preserved:** Random Forest is retained as the production reference model. Supplying Random Forest with the 185-dimensional multi-scale dynamic features (`M1_Dynamics_Only`) yields the strongest 3-class zero-shot performance (Macro F1: **0.4677**, Acc: **46.67%**).
2. **Personal Calibration Value Confirmed:** Subtracting individual resting Alert baselines (`B2_AlertCalibrated_RF`) reduces inter-subject variance and boosts Macro F1 to **0.5260** and Video Accuracy to **54.17%** on transitional fatigue states.
3. **Small-Cohort Tabular Dynamics:** Tree ensembles systematically generalize better than small continuous neural MLPs under small-cohort tabular LOSO cross-validation (24 subjects, ~1,380 samples per training fold) with weak video-level ground truth.
4. **Backend Stability Certified:**
   - MediaPipe FaceMesh C++ resources are cleanly released via `close()`, `__enter__`, and `__exit__`.
   - Continuous frame streaming is bridged to 30-second window ML features via `StreamingFeatureAggregator`.
   - Division-by-zero guards and timestamp-validated blink detectors guarantee robust operation across variable hardware frame rates.
   - 43/43 automated tests pass in 1.07 seconds.
