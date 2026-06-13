# ROC Curve Analysis

ROC-AUC measures how well a model separates liver disease records from no-disease records across different classification thresholds. A higher ROC-AUC value means better separation in this academic dataset.

| Model | ROC_AUC |
| --- | --- |
| Logistic Regression | 0.832 |
| Random Forest | 0.7571 |
| K-Nearest Neighbors | 0.7089 |
| Decision Tree | 0.455 |

The best model by ROC-AUC is Logistic Regression. This is different from the best model by test F1-score, which is Random Forest.
