# JRBA – AI/ML Developer

## Project Description
Practical assessment repository for **JRBA Section 2 – AI/ML Developer** (Register Number: `2312025`).

## Job Role & Assessment Overview
- **Job Role:** AI/ML Developer
- **Assessment:** JRBA Section 2 Practical Assessment
- **Python Version:** 3.10 – 3.13

## Technologies Used
- Python (3.10 – 3.13)
- `pandas`
- `scikit-learn`
- `matplotlib`
- `pytest`
- GitHub Actions (CI/CD)

## Overview of Assessment Tasks
1. **Task 1 – Data Preparation & Exploration (`prep.py`):** Load, clean, explore, and preprocess the dataset for downstream modeling.
2. **Task 2 – Model Building, Evaluation & Fairness (`train.py`):** Train and evaluate machine learning models, including fairness checks and metrics.
3. **Task 3 – NLP & Text Classification (`tickets.py`):** Implement NLP and text classification for support tickets.
4. **Task 4 – Debugging, Testing & Version Control (`ml_utils.py`, `tests/`, GitHub Actions):** Debug utility code, write automated unit tests with `pytest`, and maintain version control with GitHub Actions CI.
5. **Task 5 – Responsible AI Use (`AI Usage Log`):** Document responsible AI usage throughout the assessment.

## Setup Instructions
*(To be completed later if needed.)*

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

| Command | Description |
| :--- | :--- |
| `python prep.py` | Clean `data/customers.csv`, print summary stats, and save `out/customers_clean.csv` and `out/eda.png`. |
| `python train.py` | Train and evaluate churn models, run 5-fold CV, leakage & fairness checks, and save `out/metrics.json`. |
| `python tickets.py "<ticket text>"` | Classify a support ticket message into a category or route low-confidence text to `needs_human`. |
