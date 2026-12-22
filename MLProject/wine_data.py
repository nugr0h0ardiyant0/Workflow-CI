import os
from pathlib import Path

import mlflow
import pandas as pd


def load_data():
    if not os.getenv("MLFLOW_RUN_ID"):
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
        mlflow.set_experiment("Wine Quality - Nugroho Ardiyanto")
    directory = Path(__file__).parent / "wine_preprocessing"
    train, test = [pd.read_csv(directory / f"{part}.csv") for part in ("train", "test")]
    y_train, y_test = train.pop("target"), test.pop("target")
    assert list(train) == list(test) and "quality" not in train
    return train, y_train, test, y_test
