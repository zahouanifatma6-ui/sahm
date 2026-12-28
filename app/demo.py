"""Gradio demo. Run from the project folder: python app/demo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr

from src.ml.companies import COMPANIES
from src.ml.data import LABELS
from src.ml.predict import available, explain
from src.ml.preprocess import focus

MODELS = available()


def analyse(article, company, model_name):
    if not article.strip():
        return {}, []
    text = focus("", article, company or "")
    proba = MODELS[model_name]
    p = proba([text])[0]
    _, words = explain(text, proba, samples=300)
    weights = {w.lower(): v for w, v in words}
    marked = []
    for word in text.split():
        v = weights.get(word.strip(".,;:!?()«»\"'").lower())
        marked.append((word + " ", None if v is None else ("pour" if v > 0 else "contre")))
    return {label: float(x) for label, x in zip(LABELS, p)}, marked


if not MODELS:
    raise SystemExit("No trained model in models/. Train first.")

gr.Interface(
    fn=analyse,
    inputs=[gr.Textbox(lines=8, label="Article ou titre"),
            gr.Dropdown(sorted(COMPANIES), label="Entreprise (ticker)"),
            gr.Radio(list(MODELS), value=list(MODELS)[-1], label="Modèle")],
    outputs=[gr.Label(label="Sentiment"), gr.HighlightedText(label="Mots influents (LIME)")],
    title="TunisFinSent",
    flagging_mode="never",
).launch()
