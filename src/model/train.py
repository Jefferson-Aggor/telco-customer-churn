import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, accuracy_score, precision_score, f1_score, average_precision_score

import mlflow

from model.tune import tune_model

# best_xgb_params: dict = {
#     'n_estimators': 271,
#     'learning_rate': 0.16202,
#     'max_depth': 7,
#     'subsample': 0.9993595834117607,
#     'colsample_bytree': 0.7877,
#     'min_child_weight': 10,
#     'gamma': 3.8280,
#     'reg_alpha': 4.1338,
#     'reg_lambda': 0.4117,
#     'n_jobs': -1,
#     'random_state': 42,
#     'eval_metric': 'logloss'
# }

def train_model(df: pd.DataFrame, target_col="Churn", threshold=0.25):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    best_params = tune_model(X_train, y_train, n_trials=30)

    model = XGBClassifier(**best_params)

    with mlflow.start_run():
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)

        mlflow.log_params(best_params)
        mlflow.log_param("threshold", threshold)

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "pr_auc":    average_precision_score(y_test, proba),
        }

        mlflow.log_metrics(metrics)

        mlflow.xgboost.log_model(model, name="model")

    return model, metrics