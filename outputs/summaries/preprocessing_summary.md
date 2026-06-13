# Preprocessing Summary

The pipeline assigns clear column names to the Indian Liver Patient Dataset. If the CSV does not contain headers, the expected ILPD column names are applied automatically.

The original target column is treated as `Selector`, where 1 means liver disease and 2 means no liver disease. For machine learning, this target is converted into `Target`, where 1 means liver disease and 0 means no disease.

Missing value handling is performed inside the sklearn preprocessing pipeline. Numeric columns use median imputation. Gender uses most-frequent imputation. Missing values found before preprocessing: Albumin_and_Globulin_Ratio: 4.

Gender is encoded with one-hot encoding inside the model pipeline. Numeric features are scaled after imputation. Scaling is especially useful for Logistic Regression and K-Nearest Neighbors because these models are affected by feature magnitude.

The data is split into training and testing sets using an 80 percent training and 20 percent testing split with `random_state=42`. Stratification is used so that both sets keep a similar liver disease and no-disease class distribution.

The implementation uses sklearn `Pipeline` and `ColumnTransformer`. This prevents data leakage because imputation, encoding, and scaling are fitted only on training data during model training and cross-validation.
