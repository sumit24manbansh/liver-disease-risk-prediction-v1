# Liver Disease Risk Prediction

This repository contains a reproducible Python analysis pipeline for the BCA Data Analytics project **Liver Disease Risk Prediction Using Indian Patient Data**.

The pipeline uses the Indian Liver Patient Dataset and generates analysis tables, figures, metrics, and Markdown summaries for report writing. It is an academic machine learning project only. It must not be used as a diagnostic or clinical decision system.

## Project Structure

```text
data/
  Indian_Liver_Patient_Dataset.csv
src/
  liver_disease_project/
    pipeline.py
outputs/
  tables/
  figures/
  metrics/
  summaries/
notebooks/
```

## Dataset

Place the real dataset at:

```text
data/Indian_Liver_Patient_Dataset.csv
```

The pipeline does not download the dataset and does not create fake results. If the CSV is missing, the script stops with a clear error message.

## Environment Setup With uv

This project is configured for `uv`. The virtual environment is local to the repository and should be created at:

```text
.venv/
```

Create or update the local environment:

```powershell
uv sync --python 3.11
```

Run the pipeline:

```powershell
uv run python src/liver_disease_project/pipeline.py
```

Alternatively, after activating `.venv`, run:

```powershell
python src/liver_disease_project/pipeline.py
```

## Generated Outputs

The pipeline writes outputs to:

- `outputs/tables/` for CSV tables
- `outputs/figures/` for PNG visualizations
- `outputs/metrics/` for JSON run metadata and model selection details
- `outputs/summaries/` for Markdown interpretation-ready summaries

The generated files support dataset understanding, data dictionary, missing value analysis, descriptive statistics, class and gender distribution, feature-wise analysis, correlation analysis, preprocessing explanation, model comparison, cross-validation, confusion matrix interpretation, ROC-AUC analysis, feature importance, final model selection, and report expansion notes.

## Main Command

```powershell
uv run liver-disease-pipeline
```

This command is available after `uv sync`.
