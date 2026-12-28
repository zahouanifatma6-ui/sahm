from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.config import CLASSES


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "macro_f1": f}
