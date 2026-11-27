# Traffic Collision Severity Prediction (NCDB)

A machine learning pipeline analyzing Transport Canada's **National Collision Database (NCDB)** to identify key environmental, roadway, and driver factors influencing road traffic collision outcomes.

> *Presented at the Technological Advances in Science, Medicine and Engineering (TASME) Conference, affiliated with the University of Toronto (July 2021).*

## Methodology
1. **Data Cleaning & Codebook Mapping:** Filters missing/jurisdiction-excluded NCDB codes (`U`, `X`, `Q`, `N` / `>= 77770`) across 22 collision, vehicle, and person attributes (see `docs/ncdb_data_dictionary.md`).
2. **L1 Feature Selection (`src/feature_selection.py`):** Uses Lasso regression across 165,646 valid NCDB records to rank 20 attributes and extract the top 10 predictors (`C_RALN`, `V_TYPE`, `P_USER`, `V_YEAR`, `C_TRAF`, `V_ID`, `C_HOUR`, `P_AGE`, `P_PSN`, `C_WDAY`).
3. **Classification & Decision Boundary Analysis (`src/train_evaluate.py`):** Evaluates a multivariate Logistic Regression classifier on held-out test splits and generates 2D decision boundary visualizations across feature pairs.

## Model Results & Variable Interaction Analysis

| Standardized Feature Importance | Normalized Confusion Matrix |
| :---: | :---: |
| ![Feature Importance](results/feature_importance.png) | ![Confusion Matrix](results/confusion_matrix.png) |

### Pairwise Collision Risk Heatmap (`C_RALN` vs. `C_TRAF`)
![Pairwise Risk Heatmap](results/risk_heatmap_C_RALN_C_TRAF.png)

## Setup & Usage
```bash
pip install -r requirements.txt
python src/feature_selection.py
python src/train_evaluate.py
```
