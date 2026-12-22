import argparse
import time

import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ROOT, load_config
from src.data import load_raw, make_xy, temporal_split
from src.metrics import classification_metrics, total_margin

MODELS = {
    "logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS.keys(), default="random_forest")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()

    mlflow.set_tracking_uri(str(ROOT / config["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    df = load_raw(config)
    train_df, val_df, _ = temporal_split(df, config)
    X_train, y_train = make_xy(train_df, config)
    X_val, y_val = make_xy(val_df, config)

    model = MODELS[args.model]
    start = time.time()
    model.fit(X_train, y_train)
    fit_seconds = time.time() - start

    y_pred = model.predict(X_val)
    y_score = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
    metrics = classification_metrics(y_val, y_pred, y_score)
    metrics["margin"] = total_margin(
        val_df[config["data"]["amount_col"]],
        y_val,
        y_pred,
        r=config["margin"]["r"],
    )
    metrics["fit_seconds"] = fit_seconds

    with mlflow.start_run(run_name=args.model):
        mlflow.log_param("model", args.model)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

    print(metrics)


if __name__ == "__main__":
    main()
