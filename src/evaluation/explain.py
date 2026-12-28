"""LIME explanations for three validation articles.

Usage: python -m src.evaluation.explain models/baseline_logreg.joblib
"""
import sys

from lime.lime_text import LimeTextExplainer

from src.config import CLASSES, REPORTS, SEED
from src.data_io import load
from src.models.predict import load_predictor


def explain(predict, text, samples=500):
    exp = LimeTextExplainer(class_names=CLASSES, random_state=SEED).explain_instance(
        text[:1500], lambda t: predict(list(t)), num_features=10, num_samples=samples, top_labels=1)
    return exp, exp.available_labels()[0]


if __name__ == "__main__":
    predict = load_predictor(sys.argv[1])
    X, _ = load("val")
    REPORTS.mkdir(exist_ok=True)
    for i, text in enumerate(X[:3]):
        exp, label = explain(predict, text)
        exp.save_to_file(REPORTS / f"lime_{i + 1}.html")
        print(CLASSES[label], exp.as_list(label=label)[:5])
