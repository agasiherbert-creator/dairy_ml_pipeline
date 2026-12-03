# East African Dairy ML & Visualization Pipeline

## Description
Meeting Africa's growing demand for protein-rich foods requires substantial improvements in livestock productivity under increasingly challenging climatic conditions. Here, we combine routinely collected livestock records with environmental data to unravel and predict dairy cattle performance. By capturing interactions among genetic, nutritional and climatic factors, this framework provides a scalable, cost-effective tool to support farmer decision-making, climate-resilient breeding and sustainable intensification of African dairy systems.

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


4. **Pipeline workflow**:

This pipeline represents the proceeses used in developement of the milk and heart girth model.
![An old rock in the desert](src/Images/tube_map.svg)

5. **Copyright**

This project is licensed under the MIT License. See the LICENSE file for details.


