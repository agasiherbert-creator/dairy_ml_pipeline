# East African Dairy ML & Visualization Pipeline

Unified, DRY (Don't Repeat Yourself) repository for modeling milk yield and heart girth/weight across East Africa (Tanzania, Kenya, Ethiopia, Uganda).

## Repository Structure

```text
dairy_ml_pipeline_clean/
├── .gitignore
├── pyproject.toml
├── README.md
├── run_milk.py               # Entrypoint for Milk Yield ML pipeline
├── run_weight.py             # Entrypoint for Weight/Heart Girth ML pipeline
├── run_plots.py              # Entrypoint for generating publication figures
└── src/
    └── dairy_ml_pipeline/
        ├── __init__.py
        ├── constants.py      # Centralized mappings, dictionaries & palettes
        ├── geo_utils.py      # Shared BallTree spatial & NDVI extraction utilities
        ├── preprocessing.py  # Shared imputation, encoding & feature selection
        ├── trainer.py        # Unified PyCaret + Optuna + MLflow training engine
        └── plotting.py       # Shared visualization & figure generation functions
```

## Installation & Git Setup

1. **Initialize Git**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Clean modular dairy ML pipeline"
   ```

2. **Install Package Locally (Editable Mode)**:
   ```bash
   pip install -e .
   ```

3. **Run Pipelines**:
   ```bash
   python run_milk.py
   python run_weight.py
   python run_plots.py
   ```
