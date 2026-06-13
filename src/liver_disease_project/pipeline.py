"""Reproducible analysis pipeline for the Indian Liver Patient Dataset.

The script generates tables, charts, metrics, and Markdown summaries for a
BCA Data Analytics final-year project. It does not download data or create
fake results. Place the real dataset at:

    data/Indian_Liver_Patient_Dataset.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Indian_Liver_Patient_Dataset.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"
METRICS_DIR = OUTPUT_ROOT / "metrics"
SUMMARIES_DIR = OUTPUT_ROOT / "summaries"

RAW_COLUMNS = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Proteins",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
    "Selector",
]

NUMERIC_FEATURES = [
    "Age",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Proteins",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
]

CATEGORICAL_FEATURES = ["Gender"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BIOCHEMICAL_FEATURES = [
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Proteins",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
]

CLASS_LABELS = {1: "Liver Disease", 0: "No Disease"}
CLASS_LABEL_ORDER = ["Liver Disease", "No Disease"]

BOXPLOT_FILE_NAMES = {
    "Total_Bilirubin": "boxplot_total_bilirubin_by_class.png",
    "Direct_Bilirubin": "boxplot_direct_bilirubin_by_class.png",
    "Alkaline_Phosphotase": "boxplot_alkaline_phosphotase_by_class.png",
    "Alamine_Aminotransferase": "boxplot_alamine_aminotransferase_by_class.png",
    "Aspartate_Aminotransferase": "boxplot_aspartate_aminotransferase_by_class.png",
    "Total_Proteins": "boxplot_total_proteins_by_class.png",
    "Albumin": "boxplot_albumin_by_class.png",
    "Albumin_and_Globulin_Ratio": "boxplot_albumin_and_globulin_ratio_by_class.png",
}

COLUMN_DESCRIPTIONS = {
    "Age": "Patient age in years.",
    "Gender": "Patient gender recorded as Male or Female.",
    "Total_Bilirubin": "Total bilirubin level from the blood test.",
    "Direct_Bilirubin": "Direct bilirubin level from the blood test.",
    "Alkaline_Phosphotase": "Alkaline phosphotase enzyme measurement.",
    "Alamine_Aminotransferase": "Alamine aminotransferase enzyme measurement.",
    "Aspartate_Aminotransferase": "Aspartate aminotransferase enzyme measurement.",
    "Total_Proteins": "Total protein measurement from the blood test.",
    "Albumin": "Albumin protein measurement from the blood test.",
    "Albumin_and_Globulin_Ratio": "Ratio between albumin and globulin values.",
    "Selector": "Original dataset class value, where 1 means liver disease and 2 means no liver disease.",
    "Target": "Converted target value, where 1 means liver disease and 0 means no disease.",
    "Target_Label": "Readable target label used in tables and figures.",
}

DEPENDENCY_IMPORT_ERROR: ImportError | None = None

try:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        make_scorer,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
except ImportError as exc:  # pragma: no cover - exercised only when environment is incomplete
    DEPENDENCY_IMPORT_ERROR = exc


def require_dependencies() -> None:
    """Raise a clear message when required packages are not installed."""
    if DEPENDENCY_IMPORT_ERROR is not None:
        raise ImportError(
            "Missing required Python packages. Install dependencies with "
            "`pip install -r requirements.txt` before running the pipeline."
        ) from DEPENDENCY_IMPORT_ERROR


def ensure_project_structure() -> None:
    """Create the expected folder structure if it does not exist."""
    directories = [
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "src" / "liver_disease_project",
        OUTPUT_ROOT,
        TABLES_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        SUMMARIES_DIR,
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "reports",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def normalize_name(value: Any) -> str:
    """Normalize a column name for flexible matching."""
    normalized = str(value).strip().lower()
    for character in [" ", "-", "/", "\\", "(", ")", ".", "&"]:
        normalized = normalized.replace(character, "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def canonical_column_map() -> dict[str, str]:
    """Return accepted source column names mapped to project column names."""
    return {
        "age": "Age",
        "gender": "Gender",
        "total_bilirubin": "Total_Bilirubin",
        "totalbilirubin": "Total_Bilirubin",
        "tb": "Total_Bilirubin",
        "direct_bilirubin": "Direct_Bilirubin",
        "directbilirubin": "Direct_Bilirubin",
        "db": "Direct_Bilirubin",
        "alkaline_phosphotase": "Alkaline_Phosphotase",
        "alkaline_phosphatase": "Alkaline_Phosphotase",
        "alkaline_phosphotase": "Alkaline_Phosphotase",
        "alkphos": "Alkaline_Phosphotase",
        "alamine_aminotransferase": "Alamine_Aminotransferase",
        "alanine_aminotransferase": "Alamine_Aminotransferase",
        "sgpt": "Alamine_Aminotransferase",
        "aspartate_aminotransferase": "Aspartate_Aminotransferase",
        "sgot": "Aspartate_Aminotransferase",
        "total_proteins": "Total_Proteins",
        "total_protein": "Total_Proteins",
        "totalproteins": "Total_Proteins",
        "albumin": "Albumin",
        "albumin_and_globulin_ratio": "Albumin_and_Globulin_Ratio",
        "albumin_globulin_ratio": "Albumin_and_Globulin_Ratio",
        "a_g_ratio": "Albumin_and_Globulin_Ratio",
        "ag_ratio": "Albumin_and_Globulin_Ratio",
        "selector": "Selector",
        "dataset": "Selector",
        "class": "Selector",
        "target": "Target",
    }


def apply_canonical_column_names(df: "pd.DataFrame") -> "pd.DataFrame":
    """Rename known dataset headers to the names used in this project."""
    mapping = canonical_column_map()
    rename_map = {}
    for column in df.columns:
        normalized = normalize_name(column)
        if normalized in mapping:
            rename_map[column] = mapping[normalized]
    return df.rename(columns=rename_map)


def row_looks_like_header(row: "pd.Series") -> bool:
    """Check whether the first row of a headerless read is actually a header."""
    mapping = canonical_column_map()
    normalized_values = {normalize_name(value) for value in row.tolist()}
    expected_hits = sum(value in mapping for value in normalized_values)
    return expected_hits >= 6


def load_dataset(data_path: Path = DATA_PATH) -> "pd.DataFrame":
    """Load the Indian Liver Patient Dataset from the expected local CSV path."""
    if not data_path.exists():
        raise FileNotFoundError(
            "Dataset file not found at "
            f"{data_path}. Place the real Indian Liver Patient Dataset CSV at this path "
            "and run the pipeline again."
        )

    require_dependencies()

    header_df = pd.read_csv(data_path)
    header_df = apply_canonical_column_names(header_df)
    has_expected_headers = all(column in header_df.columns for column in FEATURE_COLUMNS) and (
        "Selector" in header_df.columns or "Target" in header_df.columns
    )
    if has_expected_headers:
        return header_df

    no_header_df = pd.read_csv(data_path, header=None)
    if no_header_df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(
            "Dataset must contain 11 columns matching the Indian Liver Patient Dataset. "
            f"Found {no_header_df.shape[1]} columns in {data_path}."
        )

    if row_looks_like_header(no_header_df.iloc[0]):
        no_header_df = no_header_df.iloc[1:].reset_index(drop=True)

    no_header_df.columns = RAW_COLUMNS
    return no_header_df


def validate_dataset(df: "pd.DataFrame") -> None:
    """Validate that the dataset has the required project columns and target values."""
    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required feature columns: {missing_features}")

    if "Selector" not in df.columns and "Target" not in df.columns:
        raise ValueError("Dataset must contain either `Selector` or `Target` as the target column.")

    target_column = "Selector" if "Selector" in df.columns else "Target"
    target_values = pd.to_numeric(df[target_column], errors="coerce").dropna().astype(int)
    unique_values = set(target_values.unique().tolist())
    accepted_values = {0, 1, 2}
    if not unique_values.issubset(accepted_values):
        raise ValueError(
            f"Target column `{target_column}` has unexpected values {sorted(unique_values)}. "
            "Expected original Selector values 1 and 2, or converted Target values 0 and 1."
        )


def normalize_gender(series: "pd.Series") -> "pd.Series":
    """Clean gender labels while keeping them easy to read."""
    cleaned = series.astype(str).str.strip().str.lower()
    cleaned = cleaned.replace({"m": "male", "f": "female"})
    return cleaned.str.title()


def prepare_dataset(df: "pd.DataFrame") -> tuple["pd.DataFrame", "pd.DataFrame", "pd.Series"]:
    """Prepare columns, convert the target, and return features and target."""
    prepared = df.copy()

    for column in NUMERIC_FEATURES:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    prepared["Gender"] = normalize_gender(prepared["Gender"])

    source_target = "Selector" if "Selector" in prepared.columns else "Target"
    target_values = pd.to_numeric(prepared[source_target], errors="coerce")
    unique_values = set(target_values.dropna().astype(int).unique().tolist())

    if unique_values.issubset({1, 2}):
        prepared["Target"] = target_values.map({1: 1, 2: 0}).astype("Int64")
    elif unique_values.issubset({0, 1}):
        prepared["Target"] = target_values.astype("Int64")
    else:
        raise ValueError("Target values could not be converted to 1 = liver disease and 0 = no disease.")

    prepared = prepared.dropna(subset=["Target"]).copy()
    prepared["Target"] = prepared["Target"].astype(int)
    prepared["Target_Label"] = prepared["Target"].map(CLASS_LABELS)

    X = prepared[FEATURE_COLUMNS].copy()
    y = prepared["Target"].copy()
    return prepared, X, y


def format_value(value: Any, decimals: int = 4) -> str:
    """Format values consistently for Markdown summaries."""
    if value is None:
        return "Not available"
    try:
        if pd.isna(value):
            return "Not available"
    except Exception:
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        formatted = f"{float(value):.{decimals}f}"
        return formatted.rstrip("0").rstrip(".")
    return str(value)


def percent(part: float, total: float) -> float:
    """Return a safe percentage value."""
    if total == 0:
        return 0.0
    return float(part) / float(total) * 100.0


def summary_stats(series: "pd.Series") -> dict[str, Any]:
    """Calculate standard descriptive statistics for one numeric series."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {
            "Count": 0,
            "Mean": np.nan,
            "Median": np.nan,
            "Standard_Deviation": np.nan,
            "Minimum": np.nan,
            "Maximum": np.nan,
            "25th_Percentile": np.nan,
            "75th_Percentile": np.nan,
        }
    return {
        "Count": int(numeric.count()),
        "Mean": round(float(numeric.mean()), 4),
        "Median": round(float(numeric.median()), 4),
        "Standard_Deviation": round(float(numeric.std()), 4),
        "Minimum": round(float(numeric.min()), 4),
        "Maximum": round(float(numeric.max()), 4),
        "25th_Percentile": round(float(numeric.quantile(0.25)), 4),
        "75th_Percentile": round(float(numeric.quantile(0.75)), 4),
    }


def count_iqr_outliers(series: "pd.Series") -> int:
    """Count outliers using the standard 1.5 IQR rule."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return 0
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return int(((numeric < lower_bound) | (numeric > upper_bound)).sum())


def dataframe_to_markdown(df: "pd.DataFrame", max_rows: int | None = None) -> str:
    """Convert a DataFrame to a small GitHub-flavored Markdown table."""
    table = df.copy()
    if max_rows is not None:
        table = table.head(max_rows)
    table = table.reset_index(drop=True)
    if table.empty:
        return "_No rows available._"

    formatted = table.copy()
    for column in formatted.columns:
        formatted[column] = formatted[column].map(format_value)

    headers = [str(column) for column in formatted.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in formatted.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in formatted.columns) + " |")
    return "\n".join(lines)


def write_markdown_summary(path: Path, title: str, body: str) -> None:
    """Write a Markdown summary with a consistent title."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON output with numpy and pandas values converted safely."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            if np.isnan(value):
                return None
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    path.write_text(json.dumps(convert(payload), indent=2), encoding="utf-8")


def configure_plot_style() -> None:
    """Apply one consistent plotting style."""
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def save_current_figure(path: Path) -> None:
    """Save and close the current matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def generate_dataset_basic_summary(raw_df: "pd.DataFrame", prepared_df: "pd.DataFrame") -> None:
    """Create dataset shape and basic summary outputs."""
    row_count, column_count = raw_df.shape
    numerical_columns = raw_df.select_dtypes(include=[np.number]).shape[1]
    categorical_columns = raw_df.select_dtypes(include=["object", "category", "bool"]).shape[1]
    total_missing = int(raw_df.isna().sum().sum())
    duplicate_rows = int(raw_df.duplicated().sum())

    class_counts = prepared_df["Target"].value_counts().reindex([1, 0], fill_value=0)
    gender_counts = prepared_df["Gender"].value_counts()

    rows = [
        {"Metric": "Number of rows", "Value": row_count},
        {"Metric": "Number of columns", "Value": column_count},
        {"Metric": "Number of numerical columns", "Value": numerical_columns},
        {"Metric": "Number of categorical columns", "Value": categorical_columns},
        {
            "Metric": "Target column details",
            "Value": "Selector converted to Target where 1 = liver disease and 0 = no disease",
        },
        {"Metric": "Number of missing values", "Value": total_missing},
        {"Metric": "Number of duplicate rows", "Value": duplicate_rows},
        {"Metric": "Liver disease records", "Value": int(class_counts.loc[1])},
        {"Metric": "No disease records", "Value": int(class_counts.loc[0])},
    ]
    for gender, count in gender_counts.items():
        rows.append({"Metric": f"{gender} records", "Value": int(count)})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(TABLES_DIR / "dataset_basic_summary.csv", index=False)

    body = f"""
The dataset contains {row_count} rows and {column_count} columns before adding the converted target label.
There are {numerical_columns} numerical columns and {categorical_columns} categorical columns in the loaded dataset.

The original target column is interpreted as `Selector`, where 1 means liver disease and 2 means no liver disease.
For modeling, this is converted into `Target`, where 1 means liver disease and 0 means no disease.

The dataset has {total_missing} missing values and {duplicate_rows} duplicate rows.

## Class Distribution

{dataframe_to_markdown(class_distribution_table(prepared_df))}

## Gender Distribution

{dataframe_to_markdown(gender_distribution_table(prepared_df))}
"""
    write_markdown_summary(SUMMARIES_DIR / "dataset_basic_summary.md", "Dataset Basic Summary", body)


def create_data_dictionary(raw_df: "pd.DataFrame", prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Create a clear data dictionary for project reporting."""
    columns = list(raw_df.columns)
    if "Target" in prepared_df.columns and "Target" not in columns:
        columns.append("Target")
    if "Target_Label" in prepared_df.columns and "Target_Label" not in columns:
        columns.append("Target_Label")

    rows = []
    for column in columns:
        source_df = prepared_df if column in prepared_df.columns else raw_df
        non_null_values = source_df[column].dropna()
        example_value = non_null_values.iloc[0] if not non_null_values.empty else "Not available"
        if column in NUMERIC_FEATURES:
            role = "Numerical input feature"
        elif column == "Gender":
            role = "Categorical input feature"
        elif column == "Selector":
            role = "Original target column"
        elif column == "Target":
            role = "Converted modeling target"
        elif column == "Target_Label":
            role = "Readable class label"
        else:
            role = "Project column"

        rows.append(
            {
                "Column_Name": column,
                "Data_Type": str(source_df[column].dtype),
                "Description": COLUMN_DESCRIPTIONS.get(column, "Dataset column used in the project."),
                "Role_in_Project": role,
                "Example_Value": example_value,
                "Missing_Values_Present": "Yes" if source_df[column].isna().any() else "No",
            }
        )

    dictionary_df = pd.DataFrame(rows)
    dictionary_df.to_csv(TABLES_DIR / "data_dictionary.csv", index=False)

    body = f"""
The data dictionary explains each dataset column in simple terms so that the report writer can describe the variables clearly.

{dataframe_to_markdown(dictionary_df)}
"""
    write_markdown_summary(SUMMARIES_DIR / "data_dictionary.md", "Data Dictionary", body)
    return dictionary_df


def generate_missing_value_analysis(raw_df: "pd.DataFrame") -> "pd.DataFrame":
    """Create missing value table, bar chart, and interpretation summary."""
    total_rows = len(raw_df)
    missing_df = pd.DataFrame(
        {
            "Column_Name": raw_df.columns,
            "Missing_Count": raw_df.isna().sum().values,
            "Missing_Percentage": [percent(count, total_rows) for count in raw_df.isna().sum().values],
        }
    )
    missing_df = missing_df.sort_values(["Missing_Count", "Column_Name"], ascending=[False, True])
    missing_df["Missing_Percentage"] = missing_df["Missing_Percentage"].round(4)
    missing_df.to_csv(TABLES_DIR / "missing_value_summary.csv", index=False)

    plt.figure(figsize=(11, 5))
    sns.barplot(data=missing_df, x="Column_Name", y="Missing_Count", color="#5B8FB9")
    plt.title("Missing Values by Column")
    plt.xlabel("Column")
    plt.ylabel("Missing Count")
    plt.xticks(rotation=45, ha="right")
    save_current_figure(FIGURES_DIR / "missing_values_bar_chart.png")

    columns_with_missing = missing_df.loc[missing_df["Missing_Count"] > 0, "Column_Name"].tolist()
    if columns_with_missing:
        missing_text = "The columns with missing values are: " + ", ".join(columns_with_missing) + "."
    else:
        missing_text = "No columns have missing values in the loaded dataset."

    body = f"""
{missing_text}

The table below gives the missing count and missing percentage for every column.

{dataframe_to_markdown(missing_df)}

Median imputation is suitable for this project because the dataset contains biochemical measurements that may have skewed values and outliers. The median is less affected by extreme values than the mean, so it is a simple and stable choice for a student-level machine learning pipeline.
"""
    write_markdown_summary(SUMMARIES_DIR / "missing_value_analysis.md", "Missing Value Analysis", body)
    return missing_df


def generate_descriptive_statistics(prepared_df: "pd.DataFrame") -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Create overall and class-wise descriptive statistics."""
    rows = []
    for feature in NUMERIC_FEATURES:
        stats = summary_stats(prepared_df[feature])
        rows.append({"Feature": feature, **stats})
    descriptive_df = pd.DataFrame(rows)
    descriptive_df.to_csv(TABLES_DIR / "descriptive_statistics.csv", index=False)

    class_rows = []
    for target_value, target_label in CLASS_LABELS.items():
        class_df = prepared_df.loc[prepared_df["Target"] == target_value]
        for feature in NUMERIC_FEATURES:
            stats = summary_stats(class_df[feature])
            class_rows.append({"Class": target_label, "Feature": feature, **stats})
    by_class_df = pd.DataFrame(class_rows)
    by_class_df.to_csv(TABLES_DIR / "descriptive_statistics_by_class.csv", index=False)

    body = f"""
The descriptive statistics summarize the central tendency and spread of each numerical feature. These values support the dataset understanding and exploratory analysis sections of the report.

## Overall Statistics

{dataframe_to_markdown(descriptive_df)}

## Class-wise Statistics

{dataframe_to_markdown(by_class_df)}
"""
    write_markdown_summary(
        SUMMARIES_DIR / "descriptive_statistics_summary.md",
        "Descriptive Statistics Summary",
        body,
    )
    return descriptive_df, by_class_df


def class_distribution_table(prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Return class counts and percentages."""
    total_rows = len(prepared_df)
    counts = prepared_df["Target"].value_counts().reindex([1, 0], fill_value=0)
    return pd.DataFrame(
        [
            {
                "Target": target_value,
                "Class": CLASS_LABELS[target_value],
                "Count": int(counts.loc[target_value]),
                "Percentage": round(percent(counts.loc[target_value], total_rows), 4),
            }
            for target_value in [1, 0]
        ]
    )


def generate_class_distribution_analysis(prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Create class distribution table, chart, and Markdown explanation."""
    distribution_df = class_distribution_table(prepared_df)
    distribution_df.to_csv(TABLES_DIR / "class_distribution.csv", index=False)

    plt.figure(figsize=(7, 5))
    sns.barplot(data=distribution_df, x="Class", y="Count", order=CLASS_LABEL_ORDER)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Records")
    save_current_figure(FIGURES_DIR / "class_distribution.png")

    majority_row = distribution_df.sort_values("Count", ascending=False).iloc[0]
    minority_row = distribution_df.sort_values("Count", ascending=True).iloc[0]

    body = f"""
The dataset contains {int(majority_row['Count'])} records in the larger class ({majority_row['Class']}) and {int(minority_row['Count'])} records in the smaller class ({minority_row['Class']}).

{dataframe_to_markdown(distribution_df)}

This shows whether the dataset is balanced or imbalanced. If one class is much larger than the other, accuracy alone can be misleading because a model may get many predictions correct by favoring the majority class. Precision, recall, F1-score, and ROC-AUC provide a broader view of model performance.
"""
    write_markdown_summary(
        SUMMARIES_DIR / "class_distribution_analysis.md",
        "Class Distribution Analysis",
        body,
    )
    return distribution_df


def gender_distribution_table(prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Return gender counts and percentages."""
    total_rows = len(prepared_df)
    counts = prepared_df["Gender"].value_counts()
    rows = [
        {
            "Gender": gender,
            "Count": int(count),
            "Percentage": round(percent(count, total_rows), 4),
        }
        for gender, count in counts.items()
    ]
    return pd.DataFrame(rows)


def generate_gender_distribution_analysis(prepared_df: "pd.DataFrame") -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Create gender distribution outputs."""
    gender_df = gender_distribution_table(prepared_df)
    gender_df.to_csv(TABLES_DIR / "gender_distribution.csv", index=False)

    gender_class_counts = (
        prepared_df.groupby(["Gender", "Target_Label"], observed=False)
        .size()
        .reset_index(name="Count")
        .sort_values(["Gender", "Target_Label"])
    )
    gender_totals = gender_class_counts.groupby("Gender")["Count"].transform("sum")
    gender_class_counts["Percentage_Within_Gender"] = (
        gender_class_counts["Count"] / gender_totals * 100
    ).round(4)
    gender_class_counts.to_csv(TABLES_DIR / "gender_by_class_distribution.csv", index=False)

    plt.figure(figsize=(7, 5))
    sns.barplot(data=gender_df, x="Gender", y="Count")
    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Number of Records")
    save_current_figure(FIGURES_DIR / "gender_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=gender_class_counts, x="Gender", y="Count", hue="Target_Label", hue_order=CLASS_LABEL_ORDER)
    plt.title("Gender Distribution by Class")
    plt.xlabel("Gender")
    plt.ylabel("Number of Records")
    plt.legend(title="Class")
    save_current_figure(FIGURES_DIR / "gender_by_class_distribution.png")

    body = f"""
The gender distribution table shows the number and percentage of records for each gender category.

{dataframe_to_markdown(gender_df)}

The class-wise gender table shows how liver disease and no-disease records are distributed within each gender group.

{dataframe_to_markdown(gender_class_counts)}

This analysis supports demographic understanding of the dataset. It should not be treated as proof that gender alone can explain liver disease risk.
"""
    write_markdown_summary(
        SUMMARIES_DIR / "gender_distribution_analysis.md",
        "Gender Distribution Analysis",
        body,
    )
    return gender_df, gender_class_counts


def generate_age_analysis(prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Create age summary, distribution plot, boxplot, and interpretation."""
    rows = []
    for target_value, target_label in CLASS_LABELS.items():
        stats = summary_stats(prepared_df.loc[prepared_df["Target"] == target_value, "Age"])
        age_range = (
            stats["Maximum"] - stats["Minimum"]
            if not pd.isna(stats["Maximum"]) and not pd.isna(stats["Minimum"])
            else np.nan
        )
        rows.append({"Class": target_label, **stats, "Age_Range": round(float(age_range), 4)})
    age_summary_df = pd.DataFrame(rows)
    age_summary_df.to_csv(TABLES_DIR / "age_summary_by_class.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.histplot(data=prepared_df, x="Age", hue="Target_Label", hue_order=CLASS_LABEL_ORDER, kde=True, bins=20)
    plt.title("Age Distribution by Class")
    plt.xlabel("Age")
    plt.ylabel("Number of Records")
    save_current_figure(FIGURES_DIR / "age_distribution.png")

    plt.figure(figsize=(7, 5))
    sns.boxplot(data=prepared_df, x="Target_Label", y="Age", order=CLASS_LABEL_ORDER)
    plt.title("Age Boxplot by Class")
    plt.xlabel("Class")
    plt.ylabel("Age")
    save_current_figure(FIGURES_DIR / "age_boxplot_by_class.png")

    body = f"""
The age summary compares the age range, mean age, and median age for liver disease and no-disease records.

{dataframe_to_markdown(age_summary_df)}

Age may contribute useful information, but age alone is not enough for reliable prediction because liver disease status is also related to biochemical measurements in the dataset. A model should consider the full feature set instead of depending on a single demographic variable.
"""
    write_markdown_summary(SUMMARIES_DIR / "age_analysis.md", "Age Analysis", body)
    return age_summary_df


def generate_biochemical_feature_analysis(prepared_df: "pd.DataFrame") -> "pd.DataFrame":
    """Create class-wise biochemical statistics and boxplots."""
    rows = []
    for target_value, target_label in CLASS_LABELS.items():
        class_df = prepared_df.loc[prepared_df["Target"] == target_value]
        for feature in BIOCHEMICAL_FEATURES:
            stats = summary_stats(class_df[feature])
            rows.append(
                {
                    "Class": target_label,
                    "Feature": feature,
                    **stats,
                    "IQR_Outlier_Count": count_iqr_outliers(class_df[feature]),
                }
            )
    biochemical_df = pd.DataFrame(rows)
    biochemical_df.to_csv(TABLES_DIR / "biochemical_feature_summary_by_class.csv", index=False)

    for feature in BIOCHEMICAL_FEATURES:
        plt.figure(figsize=(7, 5))
        sns.boxplot(data=prepared_df, x="Target_Label", y=feature, order=CLASS_LABEL_ORDER)
        plt.title(f"{feature.replace('_', ' ')} by Class")
        plt.xlabel("Class")
        plt.ylabel(feature.replace("_", " "))
        save_current_figure(FIGURES_DIR / BOXPLOT_FILE_NAMES[feature])

    outlier_rows = []
    for feature in BIOCHEMICAL_FEATURES:
        outlier_rows.append({"Feature": feature, "Overall_IQR_Outlier_Count": count_iqr_outliers(prepared_df[feature])})
    outlier_df = pd.DataFrame(outlier_rows).sort_values("Overall_IQR_Outlier_Count", ascending=False)

    body = f"""
The biochemical feature summary compares mean, median, spread, and outlier counts for each class.

{dataframe_to_markdown(biochemical_df)}

## Outlier Observation

{dataframe_to_markdown(outlier_df)}

Several biochemical features may contain outliers because blood test values can vary widely across patients. The analysis uses boxplots to show these differences visually. These observations are useful for academic interpretation, but they should not be written as medical conclusions.
"""
    write_markdown_summary(
        SUMMARIES_DIR / "biochemical_feature_analysis.md",
        "Biochemical Feature Analysis",
        body,
    )
    return biochemical_df


def generate_correlation_analysis(prepared_df: "pd.DataFrame") -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Create correlation matrix, heatmap, and target correlation table."""
    encoded_gender = pd.get_dummies(prepared_df["Gender"], prefix="Gender", drop_first=True, dtype=int)
    correlation_source = pd.concat(
        [prepared_df[NUMERIC_FEATURES], encoded_gender, prepared_df[["Target"]]],
        axis=1,
    )
    correlation_matrix = correlation_source.corr(numeric_only=True).round(4)
    correlation_matrix.to_csv(TABLES_DIR / "correlation_matrix.csv")

    target_correlations = (
        correlation_matrix["Target"]
        .drop(labels=["Target"])
        .dropna()
        .reset_index()
        .rename(columns={"index": "Feature", "Target": "Correlation_With_Target"})
    )
    target_correlations["Absolute_Correlation"] = target_correlations["Correlation_With_Target"].abs()
    target_correlations["Direction"] = np.where(
        target_correlations["Correlation_With_Target"] >= 0,
        "Positive",
        "Negative",
    )
    target_correlations = target_correlations.sort_values("Absolute_Correlation", ascending=False)
    target_correlations.to_csv(TABLES_DIR / "top_correlations_with_target.csv", index=False)

    plt.figure(figsize=(11, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap")
    save_current_figure(FIGURES_DIR / "correlation_heatmap.png")

    positive = target_correlations[target_correlations["Direction"] == "Positive"].head(5)
    negative = target_correlations[target_correlations["Direction"] == "Negative"].head(5)

    body = f"""
The correlation matrix shows linear relationships between numerical features, encoded gender, and the converted target.

## Top Positive Correlations with Target

{dataframe_to_markdown(positive)}

## Top Negative Correlations with Target

{dataframe_to_markdown(negative)}

Correlation is useful for identifying simple linear patterns, but it has limitations. A low correlation does not mean a feature is useless for prediction, and a high correlation does not prove causation. Machine learning models can use combinations of features that are not fully explained by pairwise correlation alone.
"""
    write_markdown_summary(SUMMARIES_DIR / "correlation_analysis.md", "Correlation Analysis", body)
    return correlation_matrix, target_correlations


def write_preprocessing_summary(raw_df: "pd.DataFrame") -> None:
    """Write preprocessing explanation for the report."""
    missing_counts = raw_df.isna().sum()
    missing_columns = missing_counts[missing_counts > 0]
    if missing_columns.empty:
        missing_text = "No missing values were found in the loaded dataset."
    else:
        missing_text = ", ".join(f"{column}: {int(count)}" for column, count in missing_columns.items())

    body = f"""
The pipeline assigns clear column names to the Indian Liver Patient Dataset. If the CSV does not contain headers, the expected ILPD column names are applied automatically.

The original target column is treated as `Selector`, where 1 means liver disease and 2 means no liver disease. For machine learning, this target is converted into `Target`, where 1 means liver disease and 0 means no disease.

Missing value handling is performed inside the sklearn preprocessing pipeline. Numeric columns use median imputation. Gender uses most-frequent imputation. Missing values found before preprocessing: {missing_text}.

Gender is encoded with one-hot encoding inside the model pipeline. Numeric features are scaled after imputation. Scaling is especially useful for Logistic Regression and K-Nearest Neighbors because these models are affected by feature magnitude.

The data is split into training and testing sets using an 80 percent training and 20 percent testing split with `random_state={RANDOM_STATE}`. Stratification is used so that both sets keep a similar liver disease and no-disease class distribution.

The implementation uses sklearn `Pipeline` and `ColumnTransformer`. This prevents data leakage because imputation, encoding, and scaling are fitted only on training data during model training and cross-validation.
"""
    write_markdown_summary(SUMMARIES_DIR / "preprocessing_summary.md", "Preprocessing Summary", body)


def make_one_hot_encoder() -> "OneHotEncoder":
    """Create a OneHotEncoder that works across common sklearn versions."""
    try:
        return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse=False)


def build_preprocessor() -> "ColumnTransformer":
    """Build preprocessing for numeric and categorical inputs."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def model_definitions() -> dict[str, Any]:
    """Return the simple models required for the project."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }


def make_model_pipeline(model: Any) -> "Pipeline":
    """Wrap preprocessing and model training in one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def train_models(
    X: "pd.DataFrame",
    y: "pd.Series",
) -> tuple[dict[str, "Pipeline"], "pd.DataFrame", "pd.DataFrame", "pd.Series", "pd.Series"]:
    """Train all required models on a stratified train-test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    fitted_models = {}
    for model_name, model in model_definitions().items():
        pipeline = make_model_pipeline(model)
        pipeline.fit(X_train, y_train)
        fitted_models[model_name] = pipeline

    return fitted_models, X_train, X_test, y_train, y_test


def predict_positive_scores(model: "Pipeline", X: "pd.DataFrame") -> "np.ndarray":
    """Return model scores for the positive class."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def plot_metric_bar(metrics_df: "pd.DataFrame", metric_column: str, file_name: str, title: str) -> None:
    """Create one model comparison bar chart."""
    plt.figure(figsize=(8, 5))
    sns.barplot(data=metrics_df, x="Model", y=metric_column)
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(metric_column.replace("_", " "))
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    save_current_figure(FIGURES_DIR / file_name)


def evaluate_models(
    fitted_models: dict[str, "Pipeline"],
    X_test: "pd.DataFrame",
    y_test: "pd.Series",
) -> "pd.DataFrame":
    """Evaluate models on the test set and save metrics."""
    rows = []
    for model_name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        y_score = predict_positive_scores(model, X_test)
        try:
            roc_auc = roc_auc_score(y_test, y_score)
        except ValueError:
            roc_auc = np.nan

        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "ROC_AUC": round(float(roc_auc), 4) if not pd.isna(roc_auc) else np.nan,
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(["F1_Score", "ROC_AUC"], ascending=False)
    metrics_df.to_csv(TABLES_DIR / "model_test_metrics.csv", index=False)

    plot_metric_bar(metrics_df, "Accuracy", "model_comparison_accuracy.png", "Model Comparison by Accuracy")
    plot_metric_bar(metrics_df, "Precision", "model_comparison_precision.png", "Model Comparison by Precision")
    plot_metric_bar(metrics_df, "Recall", "model_comparison_recall.png", "Model Comparison by Recall")
    plot_metric_bar(metrics_df, "F1_Score", "model_comparison_f1_score.png", "Model Comparison by F1-score")
    plot_metric_bar(metrics_df, "ROC_AUC", "model_comparison_roc_auc.png", "Model Comparison by ROC-AUC")

    best_row = metrics_df.iloc[0]
    body = f"""
The table below compares the required machine learning models on the held-out test set. The models are sorted by F1-score.

{dataframe_to_markdown(metrics_df)}

On the test set, the highest F1-score is achieved by {best_row['Model']} with an F1-score of {format_value(best_row['F1_Score'])}. Accuracy is included, but model comparison should also consider precision, recall, F1-score, and ROC-AUC because the class distribution may be imbalanced.
"""
    write_markdown_summary(
        SUMMARIES_DIR / "model_test_results_summary.md",
        "Model Test Results Summary",
        body,
    )
    return metrics_df


def cross_validate_models(X: "pd.DataFrame", y: "pd.Series") -> "pd.DataFrame":
    """Run 5-fold stratified cross-validation for all models."""
    if y.value_counts().min() < CV_FOLDS:
        raise ValueError("5-fold stratified cross-validation requires at least 5 records in each class.")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    rows = []
    for model_name, model in model_definitions().items():
        pipeline = make_model_pipeline(model)
        cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
        rows.append(
            {
                "Model": model_name,
                "Mean_Accuracy": round(float(cv_results["test_accuracy"].mean()), 4),
                "Std_Accuracy": round(float(cv_results["test_accuracy"].std()), 4),
                "Mean_Precision": round(float(cv_results["test_precision"].mean()), 4),
                "Std_Precision": round(float(cv_results["test_precision"].std()), 4),
                "Mean_Recall": round(float(cv_results["test_recall"].mean()), 4),
                "Std_Recall": round(float(cv_results["test_recall"].std()), 4),
                "Mean_F1_Score": round(float(cv_results["test_f1"].mean()), 4),
                "Std_F1_Score": round(float(cv_results["test_f1"].std()), 4),
                "Mean_ROC_AUC": round(float(cv_results["test_roc_auc"].mean()), 4),
                "Std_ROC_AUC": round(float(cv_results["test_roc_auc"].std()), 4),
            }
        )

    cv_df = pd.DataFrame(rows).sort_values(["Mean_F1_Score", "Mean_ROC_AUC"], ascending=False)
    cv_df.to_csv(TABLES_DIR / "cross_validation_metrics.csv", index=False)

    plot_metric_bar(cv_df, "Mean_F1_Score", "cross_validation_f1_score.png", "Cross-validation Mean F1-score")
    plot_metric_bar(cv_df, "Mean_ROC_AUC", "cross_validation_roc_auc.png", "Cross-validation Mean ROC-AUC")

    best_row = cv_df.iloc[0]
    body = f"""
The table below reports 5-fold stratified cross-validation results.

{dataframe_to_markdown(cv_df)}

Cross-validation gives a more reliable view than a single train-test split because each model is evaluated across multiple data partitions. This reduces dependence on one random split and provides both average performance and variation through standard deviation.

The best model by mean F1-score is {best_row['Model']} with a mean F1-score of {format_value(best_row['Mean_F1_Score'])}. Mean ROC-AUC is used as a tie-breaker when F1-scores are equal.
"""
    write_markdown_summary(SUMMARIES_DIR / "cross_validation_summary.md", "Cross-validation Summary", body)
    return cv_df


def select_final_model(cv_metrics_df: "pd.DataFrame") -> str:
    """Select final model by cross-validation F1-score and ROC-AUC tie-breaker."""
    sorted_df = cv_metrics_df.copy()
    sorted_df["Mean_ROC_AUC_for_sort"] = sorted_df["Mean_ROC_AUC"].fillna(-1)
    sorted_df = sorted_df.sort_values(
        ["Mean_F1_Score", "Mean_ROC_AUC_for_sort"],
        ascending=False,
    )
    return str(sorted_df.iloc[0]["Model"])


def generate_confusion_matrix_analysis(
    final_model_name: str,
    final_model: "Pipeline",
    X_test: "pd.DataFrame",
    y_test: "pd.Series",
) -> "pd.DataFrame":
    """Create confusion matrix outputs for the selected model."""
    y_pred = final_model.predict(X_test)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual No Disease", "Actual Liver Disease"],
        columns=["Predicted No Disease", "Predicted Liver Disease"],
    )
    matrix_df.to_csv(TABLES_DIR / "confusion_matrix.csv")

    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix_df, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix: {final_model_name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    save_current_figure(FIGURES_DIR / "confusion_matrix.png")

    body = f"""
The selected model for confusion matrix analysis is {final_model_name}.

{dataframe_to_markdown(matrix_df.reset_index().rename(columns={'index': 'Actual Class'}))}

- True positives: {int(tp)} records were actual liver disease cases and were predicted as liver disease.
- True negatives: {int(tn)} records were actual no-disease cases and were predicted as no disease.
- False positives: {int(fp)} records were actual no-disease cases but were predicted as liver disease.
- False negatives: {int(fn)} records were actual liver disease cases but were predicted as no disease.

False negatives are important in healthcare-related prediction because they represent cases where a person with liver disease is missed by the model. This project is still academic and should not be treated as a diagnostic system or clinical decision tool.
"""
    write_markdown_summary(
        SUMMARIES_DIR / "confusion_matrix_interpretation.md",
        "Confusion Matrix Interpretation",
        body,
    )
    return matrix_df


def plot_roc_curves(
    fitted_models: dict[str, "Pipeline"],
    X_test: "pd.DataFrame",
    y_test: "pd.Series",
    test_metrics_df: "pd.DataFrame",
) -> None:
    """Plot ROC curves for all models and write interpretation."""
    plt.figure(figsize=(8, 6))
    roc_rows = []
    for model_name, model in fitted_models.items():
        y_score = predict_positive_scores(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc_value = roc_auc_score(y_test, y_score)
        roc_rows.append({"Model": model_name, "ROC_AUC": round(float(auc_value), 4)})
        plt.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_value:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    plt.title("ROC Curves for All Models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    save_current_figure(FIGURES_DIR / "roc_curves_all_models.png")

    roc_df = pd.DataFrame(roc_rows).sort_values("ROC_AUC", ascending=False)
    best_auc_model = str(roc_df.iloc[0]["Model"])
    best_f1_model = str(test_metrics_df.sort_values(["F1_Score", "ROC_AUC"], ascending=False).iloc[0]["Model"])
    same_model_text = (
        "This is the same model as the best model by test F1-score."
        if best_auc_model == best_f1_model
        else f"This is different from the best model by test F1-score, which is {best_f1_model}."
    )

    body = f"""
ROC-AUC measures how well a model separates liver disease records from no-disease records across different classification thresholds. A higher ROC-AUC value means better separation in this academic dataset.

{dataframe_to_markdown(roc_df)}

The best model by ROC-AUC is {best_auc_model}. {same_model_text}
"""
    write_markdown_summary(SUMMARIES_DIR / "roc_curve_analysis.md", "ROC Curve Analysis", body)


def clean_feature_name(feature_name: str) -> str:
    """Clean transformed sklearn feature names for reporting."""
    cleaned = feature_name.replace("num__", "").replace("cat__", "")
    cleaned = cleaned.replace("Gender_", "Gender: ")
    return cleaned


def transformed_feature_names(model: "Pipeline") -> list[str]:
    """Get feature names after preprocessing."""
    preprocessor = model.named_steps["preprocessor"]
    try:
        names = preprocessor.get_feature_names_out()
        return [clean_feature_name(str(name)) for name in names]
    except Exception:
        return NUMERIC_FEATURES + ["Gender"]


def generate_feature_importance(fitted_models: dict[str, "Pipeline"]) -> "pd.DataFrame":
    """Create Random Forest feature importance outputs."""
    random_forest = fitted_models["Random Forest"]
    importances = random_forest.named_steps["model"].feature_importances_
    feature_names = transformed_feature_names(random_forest)
    if len(feature_names) != len(importances):
        feature_names = [f"Feature_{index + 1}" for index in range(len(importances))]

    importance_df = pd.DataFrame(
        {
            "Feature_Name": feature_names,
            "Importance_Value": importances,
        }
    ).sort_values("Importance_Value", ascending=False)
    importance_df["Importance_Value"] = importance_df["Importance_Value"].round(6)
    importance_df["Rank"] = range(1, len(importance_df) + 1)

    high_threshold = importance_df["Importance_Value"].quantile(0.75)
    moderate_threshold = importance_df["Importance_Value"].quantile(0.40)

    def importance_level(value: float) -> str:
        if value >= high_threshold:
            return "High"
        if value >= moderate_threshold:
            return "Moderate"
        return "Low"

    importance_df["Importance_Level"] = importance_df["Importance_Value"].map(importance_level)
    importance_df.to_csv(TABLES_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(9, 6))
    sns.barplot(data=importance_df, x="Importance_Value", y="Feature_Name")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Value")
    plt.ylabel("Feature")
    save_current_figure(FIGURES_DIR / "feature_importance.png")

    top_features = importance_df.head(5)
    body = f"""
Random Forest feature importance estimates how much each transformed feature contributes to the model's decisions.

{dataframe_to_markdown(importance_df)}

The highest-ranked features in this run are: {", ".join(top_features["Feature_Name"].tolist())}. These may be meaningful because the dataset includes biochemical measurements related to liver function. This should be written as an academic model interpretation, not as a medical claim.

Importance levels use calculated thresholds from this run: High is at or above the 75th percentile of importance values, Moderate is at or above the 40th percentile, and Low is below the 40th percentile.
"""
    write_markdown_summary(SUMMARIES_DIR / "feature_importance_summary.md", "Feature Importance Summary", body)
    return importance_df


def write_final_model_selection_summary(
    final_model_name: str,
    cv_metrics_df: "pd.DataFrame",
    test_metrics_df: "pd.DataFrame",
) -> None:
    """Write final model selection explanation."""
    cv_row = cv_metrics_df.loc[cv_metrics_df["Model"] == final_model_name].iloc[0]
    test_row = test_metrics_df.loc[test_metrics_df["Model"] == final_model_name].iloc[0]

    if final_model_name == "Random Forest":
        rf_text = "Random Forest is also the selected final model in this run."
    else:
        rf_text = (
            "Random Forest was still useful for this project because it provides feature importance and can model "
            "nonlinear relationships, even though the final selected model was chosen by cross-validation metrics."
        )

    body = f"""
The selected final model is {final_model_name}.

Selection is based on the highest mean F1-score from 5-fold stratified cross-validation. Mean ROC-AUC is used as the tie-breaker. The selected model has a cross-validation mean F1-score of {format_value(cv_row['Mean_F1_Score'])} and a cross-validation mean ROC-AUC of {format_value(cv_row['Mean_ROC_AUC'])}. On the held-out test set, it has an F1-score of {format_value(test_row['F1_Score'])} and ROC-AUC of {format_value(test_row['ROC_AUC'])}.

Model selection should not depend only on accuracy because this dataset may have class imbalance. F1-score combines precision and recall, which makes it more informative when both missed liver disease cases and incorrect disease predictions matter for interpretation.

{rf_text}

Limitations include the academic nature of the dataset, possible missing values, limited patient information, no external validation dataset, and the fact that this model is not approved or suitable for diagnosis.
"""
    write_markdown_summary(SUMMARIES_DIR / "final_model_selection.md", "Final Model Selection", body)


def write_report_expansion_notes() -> None:
    """Write report expansion notes for the report writer."""
    body = """
## Chapter 1 Expansion Notes

- Introduce the problem of liver disease risk prediction as an academic data analytics topic.
- Use the dataset basic summary to describe the number of records, variables, missing values, duplicates, and target mapping.
- Mention that the project is for learning and analysis, not diagnosis.

## Chapter 2 Expansion Notes

- Use the data dictionary to explain each demographic and biochemical feature.
- Discuss why structured patient data can be used in machine learning projects.
- Include limitations of using a secondary dataset and avoid making medical claims.

## Chapter 3 Expansion Notes

- Describe data loading, column naming, target conversion, missing value handling, gender encoding, scaling, train-test split, stratification, and pipeline usage.
- Use the preprocessing summary to explain data leakage prevention.
- Explain why simple models are suitable for a BCA-level project.

## Chapter 4 Expansion Notes

- Use descriptive statistics, class distribution, gender distribution, age analysis, biochemical boxplots, and correlation outputs.
- Discuss class imbalance and why accuracy alone is not enough.
- Use figures to support observations about spread, skewness, and outliers.

## Chapter 5 Expansion Notes

- Compare Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors using test metrics and cross-validation metrics.
- Use the confusion matrix summary to explain true positives, true negatives, false positives, and false negatives.
- Use ROC curve analysis and feature importance to strengthen model interpretation.

## Chapter 6 Expansion Notes

- Summarize the selected model and explain why it was chosen.
- Discuss limitations such as small dataset size, missing values, no external validation, and academic-only use.
- Suggest future work such as larger datasets, additional clinical variables, external validation, and improved feature engineering.

## Appendix Notes

- Include generated tables, model metrics, cross-validation results, confusion matrix, feature importance table, and selected Markdown summaries.
- Add chart references for class distribution, gender distribution, age plots, biochemical boxplots, correlation heatmap, ROC curves, and feature importance.
"""
    write_markdown_summary(SUMMARIES_DIR / "report_expansion_notes.md", "Report Expansion Notes", body)


def generate_eda_plots(prepared_df: "pd.DataFrame") -> None:
    """Run EDA output functions that create plots and related tables."""
    generate_class_distribution_analysis(prepared_df)
    generate_gender_distribution_analysis(prepared_df)
    generate_age_analysis(prepared_df)
    generate_biochemical_feature_analysis(prepared_df)
    generate_correlation_analysis(prepared_df)


def expected_output_paths() -> list[Path]:
    """List the main required output files for verification metadata."""
    return [
        TABLES_DIR / "dataset_basic_summary.csv",
        SUMMARIES_DIR / "dataset_basic_summary.md",
        TABLES_DIR / "data_dictionary.csv",
        SUMMARIES_DIR / "data_dictionary.md",
        TABLES_DIR / "missing_value_summary.csv",
        FIGURES_DIR / "missing_values_bar_chart.png",
        SUMMARIES_DIR / "missing_value_analysis.md",
        TABLES_DIR / "descriptive_statistics.csv",
        TABLES_DIR / "descriptive_statistics_by_class.csv",
        SUMMARIES_DIR / "descriptive_statistics_summary.md",
        TABLES_DIR / "class_distribution.csv",
        FIGURES_DIR / "class_distribution.png",
        SUMMARIES_DIR / "class_distribution_analysis.md",
        TABLES_DIR / "gender_distribution.csv",
        TABLES_DIR / "gender_by_class_distribution.csv",
        FIGURES_DIR / "gender_distribution.png",
        FIGURES_DIR / "gender_by_class_distribution.png",
        SUMMARIES_DIR / "gender_distribution_analysis.md",
        TABLES_DIR / "age_summary_by_class.csv",
        FIGURES_DIR / "age_distribution.png",
        FIGURES_DIR / "age_boxplot_by_class.png",
        SUMMARIES_DIR / "age_analysis.md",
        TABLES_DIR / "biochemical_feature_summary_by_class.csv",
        FIGURES_DIR / "boxplot_total_bilirubin_by_class.png",
        FIGURES_DIR / "boxplot_direct_bilirubin_by_class.png",
        FIGURES_DIR / "boxplot_alkaline_phosphotase_by_class.png",
        FIGURES_DIR / "boxplot_alamine_aminotransferase_by_class.png",
        FIGURES_DIR / "boxplot_aspartate_aminotransferase_by_class.png",
        FIGURES_DIR / "boxplot_total_proteins_by_class.png",
        FIGURES_DIR / "boxplot_albumin_by_class.png",
        FIGURES_DIR / "boxplot_albumin_and_globulin_ratio_by_class.png",
        SUMMARIES_DIR / "biochemical_feature_analysis.md",
        TABLES_DIR / "correlation_matrix.csv",
        TABLES_DIR / "top_correlations_with_target.csv",
        FIGURES_DIR / "correlation_heatmap.png",
        SUMMARIES_DIR / "correlation_analysis.md",
        SUMMARIES_DIR / "preprocessing_summary.md",
        TABLES_DIR / "model_test_metrics.csv",
        FIGURES_DIR / "model_comparison_accuracy.png",
        FIGURES_DIR / "model_comparison_precision.png",
        FIGURES_DIR / "model_comparison_recall.png",
        FIGURES_DIR / "model_comparison_f1_score.png",
        FIGURES_DIR / "model_comparison_roc_auc.png",
        SUMMARIES_DIR / "model_test_results_summary.md",
        TABLES_DIR / "cross_validation_metrics.csv",
        FIGURES_DIR / "cross_validation_f1_score.png",
        FIGURES_DIR / "cross_validation_roc_auc.png",
        SUMMARIES_DIR / "cross_validation_summary.md",
        TABLES_DIR / "confusion_matrix.csv",
        FIGURES_DIR / "confusion_matrix.png",
        SUMMARIES_DIR / "confusion_matrix_interpretation.md",
        FIGURES_DIR / "roc_curves_all_models.png",
        SUMMARIES_DIR / "roc_curve_analysis.md",
        TABLES_DIR / "feature_importance.csv",
        FIGURES_DIR / "feature_importance.png",
        SUMMARIES_DIR / "feature_importance_summary.md",
        SUMMARIES_DIR / "final_model_selection.md",
        SUMMARIES_DIR / "report_expansion_notes.md",
        METRICS_DIR / "model_selection.json",
        METRICS_DIR / "pipeline_run_metadata.json",
    ]


def write_model_selection_json(
    final_model_name: str,
    cv_metrics_df: "pd.DataFrame",
    test_metrics_df: "pd.DataFrame",
) -> None:
    """Save selected model details as JSON."""
    cv_row = cv_metrics_df.loc[cv_metrics_df["Model"] == final_model_name].iloc[0].to_dict()
    test_row = test_metrics_df.loc[test_metrics_df["Model"] == final_model_name].iloc[0].to_dict()
    write_json(
        METRICS_DIR / "model_selection.json",
        {
            "selected_model": final_model_name,
            "selection_rule": "Highest cross-validation mean F1-score, with mean ROC-AUC as tie-breaker",
            "cross_validation_metrics": cv_row,
            "test_metrics": test_row,
            "random_state": RANDOM_STATE,
        },
    )


def write_pipeline_metadata(raw_df: "pd.DataFrame", prepared_df: "pd.DataFrame") -> None:
    """Save run metadata and output verification results."""
    output_status = {
        str(path.relative_to(PROJECT_ROOT)): path.exists()
        for path in expected_output_paths()
        if path.name != "pipeline_run_metadata.json"
    }
    write_json(
        METRICS_DIR / "pipeline_run_metadata.json",
        {
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "dataset_path": DATA_PATH,
            "raw_rows": int(raw_df.shape[0]),
            "raw_columns": int(raw_df.shape[1]),
            "prepared_rows": int(prepared_df.shape[0]),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cross_validation_folds": CV_FOLDS,
            "outputs_created": output_status,
        },
    )


def print_completion_summary() -> None:
    """Print the required final completion message."""
    print(
        """Analysis completed successfully.

Generated outputs:
1. Dataset summary files
2. Data dictionary files
3. Missing value analysis files
4. Descriptive statistics files
5. EDA figures
6. Model metrics
7. Cross-validation results
8. Confusion matrix analysis
9. ROC curve analysis
10. Feature importance analysis
11. Final model selection summary
12. Report expansion notes

"""
    )


def run_pipeline() -> None:
    """Run the complete analysis pipeline."""
    ensure_project_structure()
    raw_df = load_dataset(DATA_PATH)
    validate_dataset(raw_df)
    prepared_df, X, y = prepare_dataset(raw_df)
    configure_plot_style()

    generate_dataset_basic_summary(raw_df, prepared_df)
    create_data_dictionary(raw_df, prepared_df)
    generate_missing_value_analysis(raw_df)
    generate_descriptive_statistics(prepared_df)
    generate_eda_plots(prepared_df)
    write_preprocessing_summary(raw_df)

    fitted_models, _X_train, X_test, _y_train, y_test = train_models(X, y)
    test_metrics_df = evaluate_models(fitted_models, X_test, y_test)
    cv_metrics_df = cross_validate_models(X, y)
    final_model_name = select_final_model(cv_metrics_df)
    final_model = fitted_models[final_model_name]

    generate_confusion_matrix_analysis(final_model_name, final_model, X_test, y_test)
    plot_roc_curves(fitted_models, X_test, y_test, test_metrics_df)
    generate_feature_importance(fitted_models)
    write_final_model_selection_summary(final_model_name, cv_metrics_df, test_metrics_df)
    write_report_expansion_notes()
    write_model_selection_json(final_model_name, cv_metrics_df, test_metrics_df)
    write_pipeline_metadata(raw_df, prepared_df)
    print_completion_summary()


def main() -> None:
    """CLI entry point."""
    try:
        run_pipeline()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Pipeline stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
