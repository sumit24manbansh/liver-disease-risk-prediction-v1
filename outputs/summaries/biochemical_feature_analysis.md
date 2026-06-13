# Biochemical Feature Analysis

The biochemical feature summary compares mean, median, spread, and outlier counts for each class.

| Class | Feature | Count | Mean | Median | Standard_Deviation | Minimum | Maximum | 25th_Percentile | 75th_Percentile | IQR_Outlier_Count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Liver Disease | Total_Bilirubin | 416 | 4.1644 | 1.4 | 7.1448 | 0.4 | 75 | 0.8 | 3.625 | 59 |
| Liver Disease | Direct_Bilirubin | 416 | 1.9236 | 0.5 | 3.2069 | 0.1 | 19.7 | 0.2 | 1.8 | 56 |
| Liver Disease | Alkaline_Phosphotase | 416 | 319.0072 | 229 | 268.3079 | 63 | 2110 | 186 | 315.25 | 55 |
| Liver Disease | Alamine_Aminotransferase | 416 | 99.6058 | 41 | 212.7685 | 12 | 2000 | 25 | 76.5 | 51 |
| Liver Disease | Aspartate_Aminotransferase | 416 | 137.6995 | 52.5 | 337.39 | 11 | 4929 | 29.75 | 108.75 | 52 |
| Liver Disease | Total_Proteins | 416 | 6.4591 | 6.55 | 1.0947 | 2.7 | 9.6 | 5.7 | 7.2 | 5 |
| Liver Disease | Albumin | 416 | 3.0606 | 3 | 0.7866 | 0.9 | 5.5 | 2.5 | 3.625 | 2 |
| Liver Disease | Albumin_and_Globulin_Ratio | 414 | 0.9142 | 0.9 | 0.3262 | 0.3 | 2.8 | 0.7 | 1.1 | 6 |
| No Disease | Total_Bilirubin | 167 | 1.1425 | 0.8 | 1.0045 | 0.5 | 7.3 | 0.7 | 1.1 | 19 |
| No Disease | Direct_Bilirubin | 167 | 0.3964 | 0.2 | 0.5193 | 0.1 | 3.6 | 0.2 | 0.35 | 31 |
| No Disease | Alkaline_Phosphotase | 167 | 219.7545 | 186 | 140.9863 | 90 | 1580 | 161.5 | 213 | 23 |
| No Disease | Alamine_Aminotransferase | 167 | 33.6527 | 27 | 25.0604 | 10 | 181 | 20 | 37.5 | 10 |
| No Disease | Aspartate_Aminotransferase | 167 | 40.6886 | 29 | 36.4116 | 10 | 285 | 21 | 43.5 | 17 |
| No Disease | Total_Proteins | 167 | 6.5431 | 6.6 | 1.063 | 3.7 | 9.2 | 5.9 | 7.3 | 2 |
| No Disease | Albumin | 167 | 3.3443 | 3.4 | 0.7837 | 1.4 | 5 | 2.9 | 4 | 0 |
| No Disease | Albumin_and_Globulin_Ratio | 165 | 1.0296 | 1 | 0.2873 | 0.37 | 1.9 | 0.9 | 1.2 | 9 |

## Outlier Observation

| Feature | Overall_IQR_Outlier_Count |
| --- | --- |
| Total_Bilirubin | 84 |
| Direct_Bilirubin | 81 |
| Alamine_Aminotransferase | 73 |
| Alkaline_Phosphotase | 69 |
| Aspartate_Aminotransferase | 66 |
| Albumin_and_Globulin_Ratio | 10 |
| Total_Proteins | 8 |
| Albumin | 0 |

Several biochemical features may contain outliers because blood test values can vary widely across patients. The analysis uses boxplots to show these differences visually. These observations are useful for academic interpretation, but they should not be written as medical conclusions.
