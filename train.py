import json
import os
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Split df into stratified train/test sets (75%/25%, random_state=42)."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


# AI-assisted (ChatGPT), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a preprocessing + model Pipeline."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = OneHotEncoder(handle_unknown="ignore")
    preprocessor = ColumnTransformer(
        [
            ("num", num_pipe, numeric),
            ("cat", cat_pipe, categorical),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


# AI-assisted (ChatGPT), checked by me
def evaluate(pipe, X_test, y_test):
    """Evaluate a fitted pipeline on test data and return rounded metrics."""
    y_pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (ChatGPT), checked by me
def group_report(y_true, y_pred, groups):
    """Return a DataFrame of churn metrics grouped by sorted group names."""
    frame = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": groups})
    rows = []
    for name in sorted(frame["group"].unique()):
        sub = frame[frame["group"] == name]
        actual_cnt = int(sub["y_true"].sum())
        rec = (
            round(float(recall_score(sub["y_true"], sub["y_pred"], pos_label=1, zero_division=0)), 3)
            if actual_cnt > 0
            else 0.0
        )
        rows.append(
            {
                "group": name,
                "customers": int(len(sub)),
                "actual_churn_pct": round(float(sub["y_true"].mean() * 100), 1),
                "predicted_churn_pct": round(float(sub["y_pred"].mean() * 100), 1),
                "recall": rec,
            }
        )
    return pd.DataFrame(rows).set_index("group")


# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    """Train, evaluate, cross-validate, check leakage/fairness, and save metrics."""
    df = pd.read_csv("out/customers_clean.csv")
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Test churners: {int(y_test.sum())}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    metrics = {}
    fitted_pipes = {}
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        metrics[name] = evaluate(pipe, X_test, y_test)
        print(f"{name}: {metrics[name]}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )
    print(f"5-fold CV F1 (logistic_balanced): mean={cv_scores.mean():.3f}, std={cv_scores.std():.3f}")

    # Leakage experiment: add final_bill_raised as a 3rd categorical feature
    leak_cat = CATEGORICAL + ["final_bill_raised"]
    X_tr_l, X_te_l, y_tr_l, y_te_l = split_data(df, features=NUMERIC + leak_cat)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000), numeric=NUMERIC, categorical=leak_cat)
    leak_pipe.fit(X_tr_l, y_tr_l)
    metrics["logistic_leakage"] = evaluate(leak_pipe, X_te_l, y_te_l)
    print(f"logistic_leakage: {metrics['logistic_leakage']}")

    # Fairness / group report for logistic_balanced on test-set area_type
    y_pred_bal = fitted_pipes["logistic_balanced"].predict(X_test)
    report = group_report(y_test.values, y_pred_bal, df.loc[X_test.index, "area_type"].values)
    print("\nGroup report (logistic_balanced by area_type):")
    print(report)

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
