# Model Test Results Summary

The table below compares the required machine learning models on the held-out test set. The models are sorted by F1-score.

| Model | Accuracy | Precision | Recall | F1_Score | ROC_AUC |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.7607 | 0.7835 | 0.9157 | 0.8444 | 0.7571 |
| Logistic Regression | 0.735 | 0.7407 | 0.9639 | 0.8377 | 0.832 |
| K-Nearest Neighbors | 0.6838 | 0.7396 | 0.8554 | 0.7933 | 0.7089 |
| Decision Tree | 0.547 | 0.6829 | 0.6747 | 0.6788 | 0.455 |

On the test set, the highest F1-score is achieved by Random Forest with an F1-score of 0.8444. Accuracy is included, but model comparison should also consider precision, recall, F1-score, and ROC-AUC because the class distribution may be imbalanced.
