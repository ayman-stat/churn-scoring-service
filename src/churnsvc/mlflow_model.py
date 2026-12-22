"""Register the JSON model in MLflow as a pyfunc, so it can be loaded or served by MLflow too."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd

REGISTERED_NAME = "churn-scorer"


class ChurnPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from churnsvc.artifact import LogisticArtifact

        self.art = LogisticArtifact.load(context.artifacts["model_json"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return pd.Series(self.art.predict_proba(model_input), name="churn_probability")


def log_and_register(model_json: Path, example: pd.DataFrame) -> None:
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=ChurnPyfunc(),
        artifacts={"model_json": str(model_json)},
        input_example=example,
        pip_requirements=["pandas", "numpy"],
    )
    mlflow.register_model(info.model_uri, REGISTERED_NAME)
