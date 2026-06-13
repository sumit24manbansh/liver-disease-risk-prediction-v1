# Confusion Matrix Interpretation

The selected model for confusion matrix analysis is Logistic Regression.

| Actual Class | Predicted No Disease | Predicted Liver Disease |
| --- | --- | --- |
| Actual No Disease | 6 | 28 |
| Actual Liver Disease | 3 | 80 |

- True positives: 80 records were actual liver disease cases and were predicted as liver disease.
- True negatives: 6 records were actual no-disease cases and were predicted as no disease.
- False positives: 28 records were actual no-disease cases but were predicted as liver disease.
- False negatives: 3 records were actual liver disease cases but were predicted as no disease.

False negatives are important in healthcare-related prediction because they represent cases where a person with liver disease is missed by the model. This project is still academic and should not be treated as a diagnostic system or clinical decision tool.
