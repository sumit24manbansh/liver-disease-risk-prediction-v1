# Feature Importance Summary

Random Forest feature importance estimates how much each transformed feature contributes to the model's decisions.

| Feature_Name | Importance_Value | Rank | Importance_Level |
| --- | --- | --- | --- |
| Alkaline_Phosphotase | 0.1464 | 1 | High |
| Age | 0.1382 | 2 | High |
| Aspartate_Aminotransferase | 0.1346 | 3 | High |
| Alamine_Aminotransferase | 0.1278 | 4 | Moderate |
| Albumin | 0.1009 | 5 | Moderate |
| Total_Proteins | 0.0927 | 6 | Moderate |
| Total_Bilirubin | 0.091 | 7 | Low |
| Albumin_and_Globulin_Ratio | 0.0808 | 8 | Low |
| Direct_Bilirubin | 0.0698 | 9 | Low |
| Gender: Male | 0.0179 | 10 | Low |

The highest-ranked features in this run are: Alkaline_Phosphotase, Age, Aspartate_Aminotransferase, Alamine_Aminotransferase, Albumin. These may be meaningful because the dataset includes biochemical measurements related to liver function. This should be written as an academic model interpretation, not as a medical claim.

Importance levels use calculated thresholds from this run: High is at or above the 75th percentile of importance values, Moderate is at or above the 40th percentile, and Low is below the 40th percentile.
