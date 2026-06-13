# Correlation Analysis

The correlation matrix shows linear relationships between numerical features, encoded gender, and the converted target.

## Top Positive Correlations with Target

| Feature | Correlation_With_Target | Absolute_Correlation | Direction |
| --- | --- | --- | --- |
| Direct_Bilirubin | 0.246 | 0.246 | Positive |
| Total_Bilirubin | 0.2202 | 0.2202 | Positive |
| Alkaline_Phosphotase | 0.1849 | 0.1849 | Positive |
| Alamine_Aminotransferase | 0.1634 | 0.1634 | Positive |
| Aspartate_Aminotransferase | 0.1519 | 0.1519 | Positive |

## Top Negative Correlations with Target

| Feature | Correlation_With_Target | Absolute_Correlation | Direction |
| --- | --- | --- | --- |
| Albumin_and_Globulin_Ratio | -0.1631 | 0.1631 | Negative |
| Albumin | -0.1614 | 0.1614 | Negative |
| Total_Proteins | -0.035 | 0.035 | Negative |

Correlation is useful for identifying simple linear patterns, but it has limitations. A low correlation does not mean a feature is useless for prediction, and a high correlation does not prove causation. Machine learning models can use combinations of features that are not fully explained by pairwise correlation alone.
