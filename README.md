# Multi-Model Statistical and Machine Learning Framework for Predicting Hypertension Risk from Non-Invasive Measures in NHANES 2021–2023

This repository contains the fully reproducible R analysis pipeline accompanying the manuscript:

> **Obulezi, O. J., Okechukwu, C. P., Okoye, G. C., Anabike, I. C., & Hydara, A.** *Multi-Model Statistical and Machine Learning Framework for Predicting Hypertension Risk from Non-Invasive Measures in NHANES 2021–2023.*

## Overview

The pipeline implements a **TRIPOD+AI-compliant**, strictly non-invasive framework for predicting ACC/AHA Stage 1+ hypertension ($\ge 130/80$ mmHg) in non-pregnant U.S. adults ($N = 4{,}802$) using the post-pandemic **NHANES 2021–2023** cycle. Oscillometric pulse readings and laboratory assays are excluded to reflect realistic, cuff-free first-line community screening.

### Key Components
1. **Feature Engineering (20 raw/derived, 27 encoded predictors):** Demographics, social determinants of health (SDoH), direct anthropometry, and geometric adiposity indices (`WHR`, `WHtR`, `ABSI`, and `BRI`).
2. **Design-Based Survey Inference:** Complex survey-weighted logistic regression (`svyglm`) and prevalence estimation (`svyby`) using `SDMVPSU`, `SDMVSTRA`, and `WTMEC2YR`.
3. **7 Benchmarked Predictive Architectures** (stratified 70/15/15 train/calibration/test split, seed `2026`):
   - Survey-Weighted Logistic Regression (`glm`)
   - Elastic-Net Penalized Logistic Regression (`glmnet`)
   - Random Forest (`ranger`)
   - Extreme Gradient Boosting (`xgboost`)
   - Light Gradient Boosting Machine (`lightgbm`)
   - Deep Tabular Residual Neural Network (`torch` / LibTorch)
   - Convex Weighted Meta-Ensemble
4. **Explainability, Calibration & Clinical Utility:**
   - Exact **TreeSHAP** global/local attributions and bivariate dependence plots (`shapviz`)
   - Decile calibration curves and Brier scores
   - **Decision Curve Analysis (DCA)** net benefit ($p_t = 0.05\text{--}0.85$)
5. **Uncertainty & Fairness Auditing:**
   - Distribution-free **90% Split Conformal Prediction**
   - Subgroup audits across biological sex, race/ethnicity, and age strata

## Repository Structure

```text
├── script for hypertension analysis.R   # End-to-end R modeling & visualization script
├── README.md                            # Repository documentation
└── hypertension_mldl_outputs/           # Auto-generated upon execution
    ├── tables/                          # 20 publication-grade CSV tables
    └── figures/                         # 20 high-resolution PNG figures (300 DPI)
