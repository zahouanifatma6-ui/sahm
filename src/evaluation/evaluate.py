"""Final test evaluation. Run once, after all modelling choices are made."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import CLASSES, MODELS, REPORTS
from src.data_io import load
from src.evaluation.metrics import scores
from src.models.predict import load_predictor


def main():
    out = REPORTS / "results_test.csv"
    if out.exists() and "--force" not in sys.argv:
        sys.exit("The test set was already used. See reports/results_test.csv")
    X, y = load("test")
    paths = sorted(MODELS.glob("*.joblib")) + sorted(p for p in MODELS.glob("xlmr*") if p.is_dir())
    rows = []
    for path in paths:
        proba = load_predictor(path)(X)
        pred = [CLASSES[i] for i in proba.argmax(1)]
        name = path.stem
        rows.append({"model": name, **scores(y, pred)})
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=CLASSES)
        plt.title(name)
        plt.savefig(REPORTS / f"confusion_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()
        errors = pd.DataFrame({"text": X, "true": y, "predicted": pred,
                               "confidence": proba.max(1), "cause": ""})
        errors[errors.true != errors.predicted].sort_values("confidence", ascending=False).to_csv(
            REPORTS / f"errors_{name}.csv", index=False, encoding="utf-8-sig")
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    table.to_csv(out, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
