import pandas as pd

from src.config import ROOT, load_config


def load_raw(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    path = ROOT / config["data"]["raw_path"]
    df = pd.read_csv(path)
    df[config["data"]["date_col"]] = pd.to_datetime(df[config["data"]["date_col"]])
    return df


def temporal_split(df: pd.DataFrame, config: dict | None = None):
    """Découpe apprentissage / validation / test selon les dates du sujet."""
    config = config or load_config()
    date_col = config["data"]["date_col"]
    data_cfg = config["data"]
    val_start = config["split"]["val_start"]

    train = df[(df[date_col] >= data_cfg["train_start"]) & (df[date_col] < val_start)]
    val = df[(df[date_col] >= val_start) & (df[date_col] <= data_cfg["train_end"])]
    test = df[(df[date_col] >= data_cfg["test_start"]) & (df[date_col] <= data_cfg["test_end"])]
    return train, val, test


def make_xy(df: pd.DataFrame, config: dict | None = None):
    config = config or load_config()
    target = config["data"]["target"]
    drop_cols = [c for c in config["data"]["drop_cols"] if c in df.columns]
    X = df.drop(columns=drop_cols + [target, config["data"]["date_col"]], errors="ignore")
    y = df[target]
    return X, y
