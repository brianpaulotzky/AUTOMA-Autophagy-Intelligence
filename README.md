# AUTOMA — Autophagy Predictive Intelligence

**Time-series machine learning · Anomaly detection · Explainable AI · Browser inference**

[Launch live dashboard](https://brianpaulotzky.github.io/AUTOMA-Autophagy-Intelligence/) | [Verified benchmark run #18](https://github.com/brianpaulotzky/AUTOMA-Autophagy-Intelligence/actions/runs/50774783468)

AUTOMA is an end-to-end research engineering platform for forecasting next-hour activity in simulated yeast autophagy trajectories, detecting abnormal measurements and explaining model predictions. It demonstrates reproducible ML evaluation and deployment without requiring users to download a dataset.

> All reported results are synthetic engineering benchmarks, not biological or clinical validation.

<!-- BENCHMARK:START -->
## Latest synthetic benchmark

[Benchmark workflow](https://github.com/brianpaulotzky/AUTOMA-Autophagy-Intelligence/actions/runs/51249065259)

| Metric | Result |
|---|---:|
| Forecast R² | 0.9375 |
| MAE / RMSE | 3.7616 / 4.9524 |
| Average precision / ROC-AUC | 0.9471 / 0.9913 |
| Alert precision / recall | 88.25% / 89.50% |
| F1 | 0.8887 |
| Tuning / SHAP seconds | 21.79 / 4.13 |

![Forecast RMSE](docs/forecast-rmse.svg)

![Anomaly performance](docs/anomaly-performance.svg)

![TreeSHAP](docs/shap-importance.svg)

![Target robustness](docs/target-robustness.svg)

![Input resilience](docs/input-resilience.svg)

All results are synthetic. Feature importance is not causal evidence.
<!-- BENCHMARK:END -->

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

Benchmark visuals are refreshed by successful deployment workflows.
