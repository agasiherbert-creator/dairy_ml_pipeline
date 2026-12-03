# East African Dairy ML & Visualization Pipeline

Unified, DRY (Don't Repeat Yourself) repository for modeling milk yield and heart girth/weight across East Africa (Tanzania, Kenya, Ethiopia, Uganda).

## Repository Structure

```text
dairy_ml_pipeline/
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

1. **Clone the repository and create a virtual environment**:
   ```bash
   git clone https://github.com/agasiherbert-creator/dairy_ml_pipeline.git
   cd dairy_ml_pipeline
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate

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
