"""One interface for both model families: list of texts -> probabilities."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import CLASSES
from src.preprocessing.text import clean_basic, preprocess_classic


@lru_cache(maxsize=2)
def load_predictor(path):
    """path: a .joblib file, a transformer folder or a Hugging Face Hub id."""
    path = str(path)
    if path.endswith(".joblib"):
        import joblib
        model = joblib.load(path)
        order = [list(model.classes_).index(c) for c in CLASSES]
        return lambda texts: model.predict_proba([preprocess_classic(t) for t in texts])[:, order]

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(texts):
        out = []
        for i in range(0, len(texts), 16):
            enc = tok([clean_basic(t) for t in texts[i:i + 16]], truncation=True,
                      max_length=256, padding=True, return_tensors="pt")
            with torch.no_grad():
                out.append(model(**enc).logits.softmax(1).numpy())
        return np.vstack(out)

    return predict
