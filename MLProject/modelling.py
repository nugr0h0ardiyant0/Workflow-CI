"""Pilih parameter melalui validasi silang pada data latih. Semua log dibuat manual."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn import metrics as met
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from wine_data import load_data


def log_evaluation(model, X, y, prefix):
    prediction = model.predict(X)
    p = model.predict_proba(X)[:, 1]
    accuracy = met.accuracy_score(y, prediction)
    values = {
        "score": model.score(X, y),
        "accuracy_score": accuracy,
        "precision_score": met.precision_score(y, prediction, average="weighted"),
        "recall_score": met.recall_score(y, prediction, average="weighted"),
        "f1_score": met.f1_score(y, prediction, average="weighted"),
        "log_loss": met.log_loss(y, p),
        "roc_auc": met.roc_auc_score(y, p),
    }
    mlflow.log_metrics({prefix + "_" + name: value for name, value in values.items()})
    if prefix == "test":
        mlflow.log_metrics({"test_accuracy": accuracy, "test_f1": met.f1_score(y, prediction)})
        mlflow.log_dict(met.classification_report(y, prediction, output_dict=True), "report.json")
    print(prefix, values)
    for chart, name in [(met.ConfusionMatrixDisplay, "confusion_matrix"),
                        (met.RocCurveDisplay, "roc_curve"),
                        (met.PrecisionRecallDisplay, "precision_recall_curve")]:
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        chart.from_estimator(model, X, y, ax=ax)
        ax.set_title(f"Wine Quality | {prefix} | {name.replace('_', ' ')}")
        mlflow.log_figure(fig, f"{prefix}_{name}.png")
        plt.close(fig)


def main():
    X, y, Xt, yt = load_data()
    grid = {"n_estimators": [80, 160], "max_depth": [7, None], "min_samples_leaf": [1, 3]}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(RandomForestClassifier(random_state=42), grid,
                          scoring="roc_auc", cv=folds, n_jobs=2, error_score="raise")
    with mlflow.start_run(run_name="02 - Random forest grid search") as run:
        search.fit(X, y)
        best = search.best_estimator_
        mlflow.log_params(best.get_params())
        mlflow.log_params({"cv_folds": 5, "selection": "roc_auc", "candidates": 8})
        mlflow.log_metric("cv_roc_auc", search.best_score_)
        mlflow.log_input(mlflow.data.from_pandas(X.assign(target=y), targets="target",
                                                 name="wine_train"), context="training")
        log_evaluation(best, X, y, "training")
        log_evaluation(best, Xt, yt, "test")
        results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        mlflow.log_text(results.to_csv(index=False), "grid_search.csv")
        importance = pd.Series(best.feature_importances_, index=X.columns).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        importance.plot.barh(ax=ax, color="#176f66", title="Kontribusi fitur | Random forest")
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
        mlflow.log_dict({"estimator_name": type(best).__name__,
                         "estimator_class": str(type(best)), "params": best.get_params()}, "estimator.json")
        mlflow.sklearn.log_model(best, "model", signature=infer_signature(X, best.predict(X)),
                                 input_example=X.head(2), pip_requirements=str(Path(__file__).with_name("requirements.txt")))
        print("Run ID", run.info.run_id)


if __name__ == "__main__":
    main()
