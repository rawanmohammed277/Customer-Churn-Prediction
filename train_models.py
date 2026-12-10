import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/final_features_data.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_base = LogisticRegression(max_iter=1000, random_state=42)

lr_param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"],
    "class_weight": [None, "balanced"]
}

lr_grid = GridSearchCV(
    estimator=lr_base,
    param_grid=lr_param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)
best_lr = lr_grid.best_estimator_

lr_cv_scores = cross_val_score(best_lr, X_train, y_train, cv=cv, scoring="roc_auc")

rf_base = RandomForestClassifier(random_state=42)

rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": [None, "balanced"]
}

rf_grid = GridSearchCV(
    estimator=rf_base,
    param_grid=rf_param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_

rf_cv_scores = cross_val_score(best_rf, X_train, y_train, cv=cv, scoring="roc_auc")

def evaluate_model(model, model_name, X_test, y_test, cv_scores, best_params):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "Model": model_name,
        "Best_Params": str(best_params),
        "CV_ROC_AUC_Mean": round(cv_scores.mean(), 4),
        "CV_ROC_AUC_Std": round(cv_scores.std(), 4),
        "Test_Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Test_Precision": round(precision_score(y_test, y_pred), 4),
        "Test_Recall": round(recall_score(y_test, y_pred), 4),
        "Test_F1_Score": round(f1_score(y_test, y_pred), 4),
        "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Test_PR_AUC": round(average_precision_score(y_test, y_prob), 4)
    }
    
    print(f"=== {model_name} ===")
    print("Best Parameters:", best_params)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    return metrics, y_pred, y_prob

lr_metrics, lr_pred, lr_prob = evaluate_model(
    best_lr, "Logistic Regression", X_test, y_test, lr_cv_scores, lr_grid.best_params_
)

rf_metrics, rf_pred, rf_prob = evaluate_model(
    best_rf, "Random Forest", X_test, y_test, rf_cv_scores, rf_grid.best_params_
)

results_df = pd.DataFrame([lr_metrics, rf_metrics])
results_df.to_csv("results/model_evaluation_results.csv", index=False)

predictions_df = pd.DataFrame({
    "Actual_Churn": y_test.values,
    "LR_Prediction": lr_pred,
    "LR_Probability": lr_prob,
    "RF_Prediction": rf_pred,
    "RF_Probability": rf_prob
})
predictions_df.to_csv("results/predictions_probabilities.csv", index=False)

joblib.dump(best_lr, "models/logistic_regression_model.pkl")
joblib.dump(best_rf, "models/random_forest_model.pkl")