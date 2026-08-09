import optuna
from xgboost import XGBClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold


def tune_model(X, y, n_trials=30):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 50),
            "random_state": 42,
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        scores = cross_validate(
            XGBClassifier(**params), X, y, cv=cv,
            scoring=["average_precision", "recall", "precision", "f1"],
        )
        trial.set_user_attr("recall", scores["test_recall"].mean())
        trial.set_user_attr("precision", scores["test_precision"].mean())
        trial.set_user_attr("f1", scores["test_f1"].mean())

        return scores["test_recall"].mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials)

    print("Best params:", study.best_params)
    print("Best recall", round(study.best_value, 4))
    return study.best_params