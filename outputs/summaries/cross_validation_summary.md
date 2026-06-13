# Cross-validation Summary

The table below reports 5-fold stratified cross-validation results.

| Model | Mean_Accuracy | Std_Accuracy | Mean_Precision | Std_Precision | Mean_Recall | Std_Recall | Mean_F1_Score | Std_F1_Score | Mean_ROC_AUC | Std_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7153 | 0.0321 | 0.7482 | 0.0138 | 0.9062 | 0.0578 | 0.8188 | 0.0259 | 0.7541 | 0.0453 |
| Random Forest | 0.7051 | 0.0368 | 0.764 | 0.0301 | 0.8509 | 0.0457 | 0.8042 | 0.0266 | 0.7536 | 0.0302 |
| K-Nearest Neighbors | 0.6724 | 0.033 | 0.7605 | 0.032 | 0.7932 | 0.0482 | 0.7751 | 0.0246 | 0.6646 | 0.0573 |
| Decision Tree | 0.6416 | 0.0124 | 0.768 | 0.0224 | 0.7165 | 0.0475 | 0.7398 | 0.0168 | 0.5862 | 0.029 |

Cross-validation gives a more reliable view than a single train-test split because each model is evaluated across multiple data partitions. This reduces dependence on one random split and provides both average performance and variation through standard deviation.

The best model by mean F1-score is Logistic Regression with a mean F1-score of 0.8188. Mean ROC-AUC is used as a tie-breaker when F1-scores are equal.
