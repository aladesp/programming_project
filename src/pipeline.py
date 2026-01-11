from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

import xgboost as xgb


def run_pipeline(
    data_csv_path: Path,
    level_xlsx_path: Path,
    tables_dir: Path,
    figures_dir: Path,
    random_state: int = 42,
) -> None:
    """
    Full pipeline:
    1) Load raw World Bank data (wide), reshape to panel (wide indicators).
    2) Load income levels, merge.
    3) Clean, create target transition_5y.
    4) Temporal split train/val/test.
    5) Train + tune models, export metrics/tables/figures.
    6) Produce predictions + error analysis tables.
    """

    warnings.filterwarnings("ignore")

    # -------------------------
    # 1) Load & reshape DATA.csv (your notebook cells 3–13)
    # -------------------------
    df_raw = pd.read_csv(data_csv_path, nrows=4207)

    df_long = df_raw.melt(
        id_vars=["Series Name", "Series Code", "Country Name", "Country Code"],
        var_name="Year",
        value_name="Value",
    )
    df_long["Year"] = df_long["Year"].str.extract(r"(\d{4})").astype(int)
    df_long = df_long[(df_long["Year"] >= 1990) & (df_long["Year"] <= 2023)].copy()
    df_long = df_long.rename(
        columns={
            "Series Name": "indicator_name",
            "Series Code": "indicator_code",
            "Country Name": "country",
            "Country Code": "country_code",
        }
    )
    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

    panel = (
        df_long.pivot_table(
            index=["country", "country_code", "Year"],
            columns="indicator_name",
            values="Value",
        )
        .reset_index()
    )

    # -------------------------
    # 2) Load income LEVEL.xlsx (your notebook cells 16–23)
    # -------------------------
    income_raw = pd.read_excel(
        level_xlsx_path,
        sheet_name="Country Analytical History",
        header=10,
        nrows=218,
    )

    income_long = income_raw.melt(
        id_vars=["country_code", "country"],
        var_name="Year",
        value_name="IncomeLevel",
    )
    income_long["IncomeLevel"] = income_long["IncomeLevel"].replace("..", np.nan)
    income_long["Year"] = pd.to_numeric(income_long["Year"], errors="coerce")
    income_long = income_long.dropna(subset=["Year"]).copy()
    income_long["Year"] = income_long["Year"].astype(int)
    income_long = income_long[(income_long["Year"] >= 1990) & (income_long["Year"] <= 2023)].copy()

    mapping = {"L": 1, "LM": 2, "UM": 3, "H": 4}
    income_long["IncomeLevel_num"] = income_long["IncomeLevel"].map(mapping)

    # keep only countries that exist in LEVEL
    valid_codes = set(income_long["country_code"])
    panel = panel[panel["country_code"].isin(valid_codes)].copy()

    # merge
    panel_merged = panel.merge(
        income_long[["country_code", "Year", "IncomeLevel", "IncomeLevel_num"]],
        on=["country_code", "Year"],
        how="left",
    )

    # exports missingness + countries list (your cells 35–42)
    missing_by_indicator = panel_merged.isna().mean().sort_values(ascending=False) * 100
    missing_by_indicator.to_csv(tables_dir / "missing_by_indicator.csv", header=["pct_missing"])

    missing_by_country = (
        panel_merged.set_index(["country", "Year"]).isna().mean(axis=1).groupby(level=0).mean().sort_values(ascending=False) * 100
    )
    missing_by_country.to_csv(tables_dir / "missing_by_country.csv", header=["pct_missing"])

    countries_df = (
        panel_merged[["country", "country_code"]].drop_duplicates().sort_values("country").reset_index(drop=True)
    )
    countries_df.to_csv(tables_dir / "countries_list.csv", index=False)

    # -------------------------
    # 3) Drop some variables (your cell 43)
    # -------------------------
    vars_to_drop = [
        "Literacy rate, adult total (% of people ages 15 and above)",
        "School enrollment, secondary (% gross)",
        "Gross savings (% of GDP)",
        "Inflation, consumer prices (annual %)",
        "Current account balance (% of GDP)",
        "GNI, Atlas method (current US$)",
    ]
    panel_clean = panel_merged.drop(columns=[c for c in vars_to_drop if c in panel_merged.columns])

    # -------------------------
    # 4) EDA Figures (cells 50–53)
    # -------------------------
    df = panel_clean.copy()
    evolution_counts = df.groupby(["Year", "IncomeLevel"]).size().reset_index(name="Count")
    evolution_pivot = evolution_counts.pivot(index="Year", columns="IncomeLevel", values="Count")

    plt.figure(figsize=(12, 6))
    for col in evolution_pivot.columns:
        plt.plot(evolution_pivot.index, evolution_pivot[col], label=col)
    plt.title("Evolution of the number of countries per income group (1990–2023)")
    plt.xlabel("Year")
    plt.ylabel("Number of countries")
    plt.legend(title="Income group")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "evolution_lineplot_income_groups.png", dpi=300, bbox_inches="tight")
    plt.close()

    ordered_cols = [c for c in ["L", "LM", "UM", "H"] if c in evolution_pivot.columns]
    heatmap_data = evolution_pivot[ordered_cols]

    plt.figure(figsize=(14, 7))
    ax = sns.heatmap(
        heatmap_data,
        cmap="Blues",
        annot=False,
        cbar_kws={"label": "Number of countries"},
        linewidths=0.3,
        linecolor="white",
    )
    plt.title("Evolution of income group distribution across years", fontsize=16)
    plt.xlabel("Income group", fontsize=12)
    plt.ylabel("Year", fontsize=12)
    ax.set_xticklabels(["Low", "Lower-Middle", "Upper-Middle", "High"][: len(ordered_cols)], rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(figures_dir / "heatmap_income_groups_over_time.png", dpi=300, bbox_inches="tight")
    plt.close()

    # transition matrices
    df_t = panel_clean[["country_code", "Year", "IncomeLevel"]].copy().sort_values(["country_code", "Year"])
    df_t["NextLevel"] = df_t.groupby("country_code")["IncomeLevel"].shift(-1)
    df_clean = df_t.dropna(subset=["NextLevel"])
    transition_matrix = pd.crosstab(df_clean["IncomeLevel"], df_clean["NextLevel"])

    plt.figure(figsize=(8, 6))
    sns.heatmap(transition_matrix, annot=True, fmt="d", cmap="Blues", cbar_kws={"label": "Number of transitions"}, linewidths=0.5)
    plt.title("Income group transition matrix (year-to-year)", fontsize=15)
    plt.xlabel("Next year's income group")
    plt.ylabel("Current income group")
    plt.tight_layout()
    plt.savefig(figures_dir / "transition_matrix_year_to_year.png", dpi=300, bbox_inches="tight")
    plt.close()

    df_t["Income_t5"] = df_t.groupby("country_code")["IncomeLevel"].shift(-5)
    df_5y = df_t.dropna(subset=["Income_t5"])
    transition_matrix_5y = pd.crosstab(df_5y["IncomeLevel"], df_5y["Income_t5"])

    plt.figure(figsize=(8, 6))
    sns.heatmap(transition_matrix_5y, annot=True, fmt="d", cmap="Purples", linewidths=0.5, cbar_kws={"label": "Number of 5-year transitions"})
    plt.title("Income group transition matrix (t to t+5)", fontsize=15)
    plt.xlabel("Income group in t+5")
    plt.ylabel("Income group at time t")
    plt.tight_layout()
    plt.savefig(figures_dir / "transition_matrix_t_to_t5.png", dpi=300, bbox_inches="tight")
    plt.close()

    # -------------------------
    # 5) Create target transition_5y (cells 55–59)
    # -------------------------
    income_order = {"L": 1, "LM": 2, "UM": 3, "H": 4}
    panel_clean["IncomeLevel_num"] = panel_clean["IncomeLevel"].map(income_order)

    panel_clean = panel_clean.sort_values(["country_code", "Year"]).copy()
    panel_clean["IncomeLevel_num_t5"] = panel_clean.groupby("country_code")["IncomeLevel_num"].shift(-5)
    panel_clean["transition_5y"] = (panel_clean["IncomeLevel_num_t5"] > panel_clean["IncomeLevel_num"]).astype(int)

    panel_ml = panel_clean.dropna(subset=["IncomeLevel_num_t5"]).copy()

    # -------------------------
    # 6) Temporal split (cell 60)
    # -------------------------
    train = panel_ml[panel_ml["Year"] <= 2010].copy()
    val = panel_ml[(panel_ml["Year"] >= 2011) & (panel_ml["Year"] <= 2018)].copy()
    test = panel_ml[panel_ml["Year"] >= 2014].copy()

    # -------------------------
    # 7) Features + X/y (cell 66)
    # -------------------------
    features = [
        "Year",
        "GDP (constant 2015 US$)",
        "GDP per capita (constant 2015 US$)",
        "GDP growth (annual %)",
        "Foreign direct investment, net inflows (% of GDP)",
        "Life expectancy at birth, total (years)",
        "Fertility rate, total (births per woman)",
        "Urban population (% of total population)",
        "Population growth (annual %)",
        "Industry (including construction), value added (% of GDP)",
        "Exports of goods and services (% of GDP)",
    ]

    y_train = train["transition_5y"]
    y_val = val["transition_5y"]
    y_test = test["transition_5y"]

    X_train = train[features]
    X_val = val[features]
    X_test = test[features]

    # -------------------------
    # 8) Pipelines (cell 67)
    # -------------------------
    pipe_logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=random_state)),
    ])

    pipe_svm = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", SVC(class_weight="balanced", probability=True, random_state=random_state)),
    ])

    pipe_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            class_weight="balanced",
            n_estimators=500,
            max_depth=None,
            random_state=random_state,
        )),
    ])

    pipe_xgb = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", xgb.XGBClassifier(
            objective="binary:logistic",
            scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1]),
            eval_metric="logloss",
            random_state=random_state,
        )),
    ])

    # -------------------------
    # 9) GridSearch (cells 69–72)
    # -------------------------
    best_logreg = GridSearchCV(
        pipe_logreg,
        {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"]},
        cv=3, scoring="f1", n_jobs=-1
    ).fit(X_train, y_train).best_estimator_

    best_svm = GridSearchCV(
        pipe_svm,
        {"clf__C": [0.1, 1, 10], "clf__kernel": ["rbf", "linear"]},
        cv=3, scoring="f1", n_jobs=-1
    ).fit(X_train, y_train).best_estimator_

    best_rf = GridSearchCV(
        pipe_rf,
        {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10]},
        cv=3, scoring="f1", n_jobs=-1
    ).fit(X_train, y_train).best_estimator_

    best_xgb = GridSearchCV(
        pipe_xgb,
        {"clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.05, 0.1, 0.2]},
        cv=3, scoring="f1", n_jobs=-1
    ).fit(X_train, y_train).best_estimator_

    models_best = {
        "LogReg": best_logreg,
        "SVM": best_svm,
        "RandomForest": best_rf,
        "XGBoost": best_xgb,
    }

    # -------------------------
    # 10) Eval on VAL (cells 75–76) + save
    # -------------------------
    for name, model in models_best.items():
        y_pred = model.predict(X_val)

        report = classification_report(y_val, y_pred, output_dict=True)
        pd.DataFrame(report).to_csv(tables_dir / f"{name}_classification_report.csv")

        cm = confusion_matrix(y_val, y_pred)
        df_cm = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
        df_cm.to_csv(tables_dir / f"{name}_confusion_matrix.csv")

        plt.figure(figsize=(5, 4))
        sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
        plt.title(f"{name} — Confusion Matrix")
        plt.tight_layout()
        plt.savefig(figures_dir / f"{name}_confusion_matrix.png")
        plt.close()

        # ROC
        y_scores = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val)
        fpr, tpr, _ = roc_curve(y_val, y_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve — {name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / f"{name}_ROC_AUC.png")
        plt.close()

    # feature importance
    rf = best_rf.named_steps["clf"]
    pd.DataFrame({"feature": features, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)\
        .to_csv(tables_dir / "RandomForest_feature_importance.csv", index=False)

    xgb_model = best_xgb.named_steps["clf"]
    pd.DataFrame({"feature": features, "importance": xgb_model.feature_importances_}).sort_values("importance", ascending=False)\
        .to_csv(tables_dir / "XGBoost_feature_importance.csv", index=False)

    # -------------------------
    # 11) Eval on TEST (cells 79–80) + save
    # -------------------------
    for name, model in models_best.items():
        y_pred_test = model.predict(X_test)

        report_test = classification_report(y_test, y_pred_test, output_dict=True)
        pd.DataFrame(report_test).to_csv(tables_dir / f"{name}_TEST_classification_report.csv")

        cm_test = confusion_matrix(y_test, y_pred_test)
        df_cm_test = pd.DataFrame(cm_test, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
        df_cm_test.to_csv(tables_dir / f"{name}_TEST_confusion_matrix.csv")

        plt.figure(figsize=(5, 4))
        sns.heatmap(df_cm_test, annot=True, cmap="Blues", fmt="d")
        plt.title(f"{name} — Confusion Matrix (TEST)")
        plt.tight_layout()
        plt.savefig(figures_dir / f"{name}_TEST_confusion_matrix.png")
        plt.close()

        y_scores = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve — {name} (TEST)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / f"{name}_TEST_ROC_AUC.png")
        plt.close()

    # -------------------------
    # 12) Save full predictions (cells 81–82)
    # -------------------------
    X_full = panel_ml[features]

    # XGB predictions
    proba_xgb = best_xgb.predict_proba(X_full)[:, 1]
    pred_xgb = best_xgb.predict(X_full)
    out_xgb = panel_ml.copy()
    out_xgb["pred_transition_5y"] = pred_xgb
    out_xgb["pred_transition_proba"] = proba_xgb
    out_xgb.to_csv(tables_dir / "predictions_t5_xgb.csv", index=False)

    # RF predictions
    proba_rf = best_rf.predict_proba(X_full)[:, 1]
    pred_rf = best_rf.predict(X_full)
    out_rf = panel_ml.copy()
    out_rf["pred_transition_5y"] = pred_rf
    out_rf["pred_transition_proba"] = proba_rf
    out_rf.to_csv(tables_dir / "predictions_t5_rf.csv", index=False)

    # -------------------------
    # 13) Detailed test analysis (cells 87–124)
    # -------------------------
    y_pred_test = best_xgb.predict(X_test)
    y_proba_test = best_xgb.predict_proba(X_test)[:, 1]

    df_analysis = panel_ml.loc[X_test.index, ["country", "country_code", "Year", "IncomeLevel"]].copy()
    df_analysis["true_transition"] = y_test.values
    df_analysis["pred_transition"] = y_pred_test
    df_analysis["proba_transition"] = y_proba_test

    def error_type(row):
        if row.true_transition == 1 and row.pred_transition == 1:
            return "TP"
        elif row.true_transition == 0 and row.pred_transition == 0:
            return "TN"
        elif row.true_transition == 0 and row.pred_transition == 1:
            return "FP"
        else:
            return "FN"

    df_analysis["error_type"] = df_analysis.apply(error_type, axis=1)
    df_analysis.to_csv(tables_dir / "XGB_test_detailed_predictions.csv", index=False)

    proba_by_income = df_analysis.groupby("IncomeLevel")["proba_transition"].mean().reset_index()
    proba_by_income.to_csv(tables_dir / "proba_mean_by_income_group.csv", index=False)

    top10_up = df_analysis.sort_values("proba_transition", ascending=False).head(10)
    top10_up = top10_up[[
        "country", "country_code", "Year", "IncomeLevel",
        "proba_transition", "true_transition", "pred_transition", "error_type"
    ]]
    top10_up.to_csv(tables_dir / "top10_highest_transition_probability.csv", index=False)

    low_prob = df_analysis[df_analysis["proba_transition"] < 0.2]
    low_prob.to_csv(tables_dir / "low_transition_probability_countries.csv", index=False)
