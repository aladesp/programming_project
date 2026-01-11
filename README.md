# Predicting 5-Year Income Group Transitions

This project predicts whether a country will transition to a higher World Bank income group within the next 5 years, using macroeconomic indicators and supervised machine learning models.

## Project structure

```
programming\_project/
├── main.py
├── project_report.pdf
├── src/
│ ├── init.py
│ └── pipeline.py
├── data/
│ └── raw/
│ ├── DATA.csv
│ └── LEVEL.xlsx
├── results/
│ ├── tables/
│ └── figures/
└── notebooks/
└── modeling.ipynb
```

## How to run the project

Clone the repository and navigate to the project root directory:

```
bash
cd programming_project
pip install -r requirements.txt
python main.py
```

The full pipeline will run automatically:

* data loading
* preprocessing
* model training and evaluation
* export of results

## Outputs

After running python main.py, the following outputs are generated.

## Tables (results/tables/)

Examples:
`XGBoost_TEST_classification_report.csv`
`XGB_test_detailed_predictions.csv`
`predictions_t5_xgb.csv`
`proba_mean_by_income_group.csv`
`top10_highest_transition_probability.csv`

## Figures (results/figures/)

Examples:
`XGBoost_TEST_ROC_AUC.png`
`XGBoost_TEST_confusion_matrix.png`
`transition_matrix_t_to_t5.png`
`heatmap_income_groups_over_time.png`

## Reproducibility

All paths are relative.
A fixed random seed is used (random\_state = 42).
The project can be run on a fresh environment by installing the required dependencies.

## Notes

Running the full pipeline (GridSearch and XGBoost) may take a few minutes depending on the environment.