import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr

from src.config import CLASSES
from src.evaluation.explain import explain
from src.models.predict import load_predictor

# Set MODEL to a .joblib file, a folder or a Hugging Face Hub id
MODEL = os.getenv("MODEL", str(ROOT / "models/baseline_logreg.joblib"))
predict = load_predictor(MODEL)


def analyse(text):
    if not text.strip():
        return {}, []
    proba = predict([text])[0]
    exp, label = explain(predict, text, samples=200)
    words = [[w, round(float(s), 3)] for w, s in exp.as_list(label=label)]
    return {c: float(p) for c, p in zip(CLASSES, proba)}, words


gr.Interface(
    analyse,
    gr.Textbox(lines=8, label="Headline or article"),
    [gr.Label(label="Sentiment"),
     gr.Dataframe(headers=["word", "weight for the predicted class"])],
    title="Sahm",
    flagging_mode="never",
).launch()
