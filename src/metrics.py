import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    metrics = {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    return metrics


def transaction_margin(amount: float, y_true: int, y_pred: int, r: float = 0.05) -> float:
    """Marge d'une transaction selon la matrice de coûts du sujet."""
    if y_true == 0 and y_pred == 0:  # TN
        return r * amount
    if y_true == 1 and y_pred == 0:  # FN
        if amount <= 20:
            return 0.0
        if amount <= 50:
            return -0.2 * amount
        if amount <= 100:
            return -0.3 * amount
        if amount <= 200:
            return -0.5 * amount
        return -0.8 * amount
    if y_true == 0 and y_pred == 1:  # FP
        return 0.7 * amount * r
    return 0.0  # TP


def total_margin(amounts, y_true, y_pred, r: float = 0.05) -> float:
    amounts = np.asarray(amounts, dtype=float)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(
        sum(transaction_margin(m, yt, yp, r) for m, yt, yp in zip(amounts, y_true, y_pred))
    )
