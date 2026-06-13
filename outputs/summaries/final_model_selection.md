# Final Model Selection

The selected final model is Logistic Regression.

Selection is based on the highest mean F1-score from 5-fold stratified cross-validation. Mean ROC-AUC is used as the tie-breaker. The selected model has a cross-validation mean F1-score of 0.8188 and a cross-validation mean ROC-AUC of 0.7541. On the held-out test set, it has an F1-score of 0.8377 and ROC-AUC of 0.832.

Model selection should not depend only on accuracy because this dataset may have class imbalance. F1-score combines precision and recall, which makes it more informative when both missed liver disease cases and incorrect disease predictions matter for interpretation.

Random Forest was still useful for this project because it provides feature importance and can model nonlinear relationships, even though the final selected model was chosen by cross-validation metrics.

Limitations include the academic nature of the dataset, possible missing values, limited patient information, no external validation dataset, and the fact that this model is not approved or suitable for diagnosis.
