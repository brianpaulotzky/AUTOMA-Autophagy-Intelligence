# AUTOMA — Autophagy Predictive Intelligence

**Time-series machine learning · Anomaly detection · Explainable AI · Browser inference**

[Launch live dashboard](https://brianpaulotzky.github.io/AUTOMA-Autophagy-Intelligence/) | [Verified benchmark run #18](https://github.com/brianpaulotzky/AUTOMA-Autophagy-Intelligence/actions/runs/50774783468)

AUTOMA is an end-to-end research engineering platform for forecasting next-hour activity in simulated yeast autophagy trajectories, detecting abnormal measurements and explaining model predictions. It demonstrates reproducible ML evaluation and deployment without requiring users to download a dataset.

> All reported results are synthetic engineering benchmarks, not biological or clinical validation.

## Key results — V3.1

| Metric | Result |
|---|---:|
| Tuned XGBoost R² | 0.9375 |
| MAE / RMSE | 3.7616 / 4.9524 |
| Adaptive anomaly average precision | 0.9471 |
| Adaptive anomaly ROC-AUC | 0.9913 |
| Alert precision / recall | 88.25% / 89.50% |
| F1 | 0.8887 |
| False positives / true positives / false negatives | 134 / 1006 / 118 |
| Tuning time / TreeSHAP time | 20.03 s / 4.16 s |

### Forecast performance

![Verified forecast RMSE](docs/forecast-rmse.svg)

### Anomaly detection

![Verified anomaly performance](docs/anomaly-performance.svg)

Calibration-selected hour-normalized residuals increased precision from 49.22% to 88.25%, while recall declined from 98.13% to 89.50%. The 90% recall target was narrowly missed. PR-AUC is reported as average precision.

### Explainable AI

![Verified TreeSHAP importance](docs/shap-importance.svg)

Native TreeSHAP explains predictions on 2,000 held-out observations. Importance reflects model associations, not biological causality.

## Architecture

```mermaid
flowchart TD
 A[Synthetic generator] --> B[Temporal features]
 B --> C[Gene-disjoint fit calibration test]
 C --> D[Random Forest and XGBoost]
 D --> E[Conformal intervals]
 D --> F[Residual anomaly detection]
 D --> G[TreeSHAP and tree export]
 E --> H[GitHub Pages dashboard]
 F --> H
 G --> H
```

## Reproducibility

5,919 simulated genes, 20 hourly observations each, 118,380 generated rows. Test set: 1,184 genes. Tuned model fit: 3,788 genes; calibration: 947 genes. Three-fold grouped CV selects XGBoost hyperparameters. Gene-level conformal intervals achieved 89.61% simultaneous trajectory coverage against a 90% target.

Run the synthetic workflow from GitHub Actions, or locally with Python 3.11:

```bash
pip install pandas==2.2.3 numpy==2.2.3 scikit-learn==1.6.1 xgboost==2.1.4
python simulate.py
python train.py synthetic.csv
```

## Limitations and next steps

Synthetic curves and injected anomalies simplify real experimental biology. The fixed nutrient phase and simulated noise may inflate performance. Severity labels are engineering categories. No human fasting or clinical recommendations are supported. Next: downloadable research reports, robustness under distribution shifts, independent experimental validation, and browser interaction testing.

Visuals are static snapshots of verified run #18, not automatically refreshed live metrics.
