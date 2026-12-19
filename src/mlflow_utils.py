"""Small MLflow helpers shared by the training and explanation scripts."""
import mlflow
from mlflow.tracking import MlflowClient

from config import MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME


def get_client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def get_model_version_for_alias(alias: str, model_name: str = REGISTERED_MODEL_NAME):
    """alias -> ModelVersion (has .version, .run_id, .tags, ...)."""
    return get_client().get_model_version_by_alias(model_name, alias)


def get_run_id_for_alias(alias: str, model_name: str = REGISTERED_MODEL_NAME) -> str:
    """alias -> model version -> run_id of the run that logged that model.

    Explanation scripts log their plots into this run, so every plot is attached
    to the model version it explains:

        with mlflow.start_run(run_id=get_run_id_for_alias("champion")):
            mlflow.log_figure(fig, "explain/pdp.png")
    """
    return get_model_version_for_alias(alias, model_name).run_id


def model_uri_for_alias(alias: str, model_name: str = REGISTERED_MODEL_NAME) -> str:
    return f"models:/{model_name}@{alias}"
