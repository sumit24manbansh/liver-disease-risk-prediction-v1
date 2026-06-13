# Data Dictionary

The data dictionary explains each dataset column in simple terms so that the report writer can describe the variables clearly.

| Column_Name | Data_Type | Description | Role_in_Project | Example_Value | Missing_Values_Present |
| --- | --- | --- | --- | --- | --- |
| Age | int64 | Patient age in years. | Numerical input feature | 65 | No |
| Gender | str | Patient gender recorded as Male or Female. | Categorical input feature | Female | No |
| Total_Bilirubin | float64 | Total bilirubin level from the blood test. | Numerical input feature | 0.7 | No |
| Direct_Bilirubin | float64 | Direct bilirubin level from the blood test. | Numerical input feature | 0.1 | No |
| Alkaline_Phosphotase | int64 | Alkaline phosphotase enzyme measurement. | Numerical input feature | 187 | No |
| Alamine_Aminotransferase | int64 | Alamine aminotransferase enzyme measurement. | Numerical input feature | 16 | No |
| Aspartate_Aminotransferase | int64 | Aspartate aminotransferase enzyme measurement. | Numerical input feature | 18 | No |
| Total_Proteins | float64 | Total protein measurement from the blood test. | Numerical input feature | 6.8 | No |
| Albumin | float64 | Albumin protein measurement from the blood test. | Numerical input feature | 3.3 | No |
| Albumin_and_Globulin_Ratio | float64 | Ratio between albumin and globulin values. | Numerical input feature | 0.9 | Yes |
| Selector | int64 | Original dataset class value, where 1 means liver disease and 2 means no liver disease. | Original target column | 1 | No |
| Target | int64 | Converted target value, where 1 means liver disease and 0 means no disease. | Converted modeling target | 1 | No |
| Target_Label | str | Readable target label used in tables and figures. | Readable class label | Liver Disease | No |
