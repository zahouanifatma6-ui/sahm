"""Sahm demo: headline analysis, batch analysis, bank news dashboard and user guide.

Run from the project root: python app/app.py
Optional bank logos: put files you are allowed to use in app/logos/, named by code (BIAT.png).
"""
import base64
import html
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import pandas as pd

from src.config import CLASSES, PROC
from src.evaluation.explain import explain
from src.models.predict import load_predictor

MODEL = os.getenv("MODEL", str(ROOT / "models/baseline_logreg.joblib"))
predict = load_predictor(MODEL)

# code: (name shown, pattern that must appear in the headline)
BANKS = {
    "AB": ("Amen Bank", r"Amen Bank"),
    "ATB": ("Arab Tunisian Bank", r"\bATB\b|Arab Tunisian Bank"),
    "TJARI": ("Attijari Bank", r"Attijari [Bb]ank"),
    "BH": ("BH Bank", r"BH [Bb]ank"),
    "BIAT": ("BIAT", r"\bBIAT\b|\bBiat\b"),
    "BNA": ("BNA", r"\bBNA\b(?! Assurance)"),
    "BT": ("Banque de Tunisie", r"Banque de Tunisie(?! et)"),
    "STB": ("STB", r"\bSTB\b"),
    "UBCI": ("UBCI", r"\bUBCI\b"),
    "UIB": ("UIB", r"\bUIB\b"),
    "WIFAK": ("Wifak Bank", r"\b[Ww]ifak\b"),
}
MARKET = r"tunindex|indice|marché boursier|bourse de tunis"
MIN_NEWS = 5
NOTE = ("Research prototype. The model often makes mistakes, especially on short headlines. "
        "This is not investment advice and does not predict share prices.")

CSS = """<style>
.sahm-head{background:#12263a;border-bottom:4px solid #c99a2e;padding:22px 26px;border-radius:6px}
.sahm-head h1{color:#fff!important;margin:0;font-size:2rem;letter-spacing:.01em}
.sahm-head p{color:#d5deea!important;margin:4px 0 0}
.sahm-note{border-left:3px solid #c99a2e;padding:6px 12px;font-size:.9rem}
.rank{width:100%;border-collapse:collapse}
.rank td,.rank th{padding:10px 8px;border-bottom:1px solid var(--border-color-primary);text-align:left}
.badge{display:inline-flex;width:44px;height:44px;border-radius:50%;background:#12263a;color:#fff;
 align-items:center;justify-content:center;font-weight:700;font-size:.7rem;border:2px solid #c99a2e}
img.badge{object-fit:contain;background:#fff}
.mix{display:flex;height:12px;min-width:160px}
.mix i{display:block;height:100%}
.scroll{overflow-x:auto}
.card{border:1px solid var(--border-color-primary);border-radius:8px;padding:18px}
.big{font-size:2rem;font-weight:700}
.bar{height:10px;background:var(--border-color-primary);border-radius:5px;margin:4px 0 12px}
.bar i{display:block;height:100%;border-radius:5px}
.text{font-size:1.1rem;line-height:2}
.text mark{color:inherit;border-radius:3px;padding:2px 4px}
.text .for{background:rgba(31,122,92,.3)}
.text .against{background:rgba(178,58,72,.3)}
.stats{display:flex;gap:32px;flex-wrap:wrap;margin-bottom:12px}
.stats b{display:block;font-size:1.6rem}
:root,.dark,.gradio-container{--body-background-fill:#0f1b24;--background-fill-primary:#0f1b24;
 --background-fill-secondary:#162734;--block-background-fill:#162734;--block-label-background-fill:#162734;
 --input-background-fill:#0f1b24;--body-text-color:#e6eef3;--body-text-color-subdued:#9db0bd;
 --block-label-text-color:#9db0bd;--block-title-text-color:#9db0bd;--border-color-primary:#2b4252;
 --button-secondary-background-fill:#203645;--button-secondary-text-color:#e6eef3;
 --table-even-background-fill:#162734;--table-odd-background-fill:#1a2e3d;--table-text-color:#e6eef3}
body,gradio-app,.gradio-container{background:#0f1b24!important;color:#e6eef3}
.gradio-container .prose *{color:inherit}
.gradio-container table,.gradio-container .rank,.gradio-container .rank th,.gradio-container .rank td{border:0;border-bottom:1px solid #2b4252}
.card,.panel{background:#162734;border:1px solid #2b4252;border-radius:10px;padding:18px}
.stats>div{background:#162734;border:1px solid #2b4252;border-radius:10px;padding:14px 22px;flex:1}
.charts{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.charts>.panel{flex:1;min-width:260px}
.donut{width:170px;height:170px;border-radius:50%;margin:10px auto;display:flex;align-items:center;justify-content:center}
.donut span{width:116px;height:116px;border-radius:50%;background:#162734;display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-weight:700}
.cols{display:flex;gap:6px;align-items:flex-end;height:190px;overflow-x:auto}
.cols div{flex:1;min-width:26px;text-align:center;font-size:.75rem}
.cols i{display:block;background:#4cc3a5;border-radius:4px 4px 0 0}
</style>"""


COLORS = {"positive": "#35a67f", "neutral": "#d4a63c", "negative": "#d4596a"}
EMPTY = '<div class="card">Your result appears here after you press Analyse.</div>'


def analyse(text):
    if not text.strip():
        return EMPTY, ""
    text = " ".join(text.split())
    proba = dict(zip(CLASSES, predict([text])[0]))
    exp, label = explain(predict, text, samples=300)
    best = max(proba, key=proba.get)
    card = (f'<div class="card">Predicted sentiment<div class="big" style="color:{COLORS[best]}">'
            f'{best.title()}</div><p>Model confidence: {proba[best]:.0%}. This is not certainty.</p>')
    for c in ("positive", "neutral", "negative"):
        card += (f'{c.title()}: {proba[c]:.0%}<div class="bar">'
                 f'<i style="width:{proba[c]:.0%};background:{COLORS[c]}"></i></div>')
    weights = {w: float(v) for w, v in exp.as_list(label=label)}
    marked = "".join(
        f'<mark class="{"for" if weights[t] > 0 else "against"}">{html.escape(t)}</mark>'
        if t in weights else html.escape(t) for t in re.split(r"(\W+)", text))
    rows = "".join(
        f'<tr><td>{html.escape(w)}</td><td>{"Supports" if v > 0 else "Opposes"} {best}</td>'
        f'<td>{abs(v):.3f}</td></tr>' for w, v in weights.items())
    why = (f'<h3>Why this result</h3><p class="text">{marked}</p><p>Green words support '
           f'the {best} result. Red words count against it.</p><table class="rank">'
           f'<tr><th>Word</th><th>Effect</th><th>Weight</th></tr>{rows}</table>')
    return card + "</div>", why


def batch(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()][:100]
    if not lines:
        return None
    proba = predict(lines)
    return pd.DataFrame({"Headline": lines,
                         "Sentiment": [CLASSES[i] for i in proba.argmax(1)],
                         "Confidence": [f"{p:.0%}" for p in proba.max(1)]})


@lru_cache(maxsize=1)
def bank_news():
    """One row per article whose headline names exactly one bank."""
    path = PROC / "corpus.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path).dropna(subset=["title", "text"])
    d = d[~d.title.str.contains(MARKET, case=False)]
    hits = pd.DataFrame({c: d.title.str.contains(p) for c, (_, p) in BANKS.items()})
    one = hits.sum(axis=1) == 1
    d = d[one].assign(bank=hits[one].idxmax(axis=1))
    proba = predict((d.title + ". " + d.text).tolist())
    d["sentiment"] = [CLASSES[i] for i in proba.argmax(1)]
    d["year"] = d.date.astype(str).str.extract(r"((?:19|20)\d\d)", expand=False)
    return d


def badge(code):
    path = Path(__file__).parent / "logos" / f"{code}.png"
    if path.exists():
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img class="badge" alt="{code}" src="data:image/png;base64,{data}">'
    return f'<span class="badge">{code}</span>'


def dashboard(year):
    d = bank_news()
    if d is None:
        return "<p>No data found. Run <code>python -m src.data.prepare</code> first.</p>"
    if year != "All years":
        d = d[d.year == year]
    rows = []
    for code, g in d.groupby("bank"):
        share = g.sentiment.value_counts(normalize=True).reindex(CLASSES, fill_value=0)
        rows.append((len(g) >= MIN_NEWS, share.positive - share.negative, len(g), code, share))
    rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    total = d.sentiment.value_counts().reindex(CLASSES, fill_value=0)
    top = (f'<div class="stats"><div><b>{len(d)}</b>articles</div><div><b>{d.bank.nunique()}</b>banks</div>'
           + "".join(f'<div><b style="color:{COLORS[c]}">{total[c] / max(len(d), 1):.0%}</b>{c}</div>'
                     for c in ("positive", "neutral", "negative")) + "</div>")
    share = total / max(len(d), 1)
    p, n = share.positive * 100, (share.positive + share.neutral) * 100
    donut = (f'<div class="donut" style="background:conic-gradient(#35a67f 0 {p}%,#d4a63c {p}% {n}%,'
             f'#d4596a {n}% 100%)"><span>{share.positive:.0%}</span></div>')
    counts = bank_news().year.dropna().value_counts().sort_index()
    cols = "".join(f'<div>{v}<i style="height:{v / counts.max() * 140:.0f}px"></i>{y}</div>'
                   for y, v in counts.items())
    top += (f'<div class="charts"><div class="panel"><b>Sentiment mix ({year.lower()})</b>{donut}'
            f'<p>Centre: share of positive articles. Green positive, gold neutral, red negative.</p></div>'
            f'<div class="panel"><b>Bank articles per year</b><div class="cols">{cols}</div></div></div>')
    body, rank = "", 0
    for enough, net, n, code, share in rows:
        rank += enough
        mix = (f'<div class="mix" title="positive {share.positive:.0%}, neutral {share.neutral:.0%}, '
               f'negative {share.negative:.0%}"><i style="width:{share.positive:.0%};background:#1f7a5c"></i>'
               f'<i style="width:{share.neutral:.0%};background:#c99a2e"></i>'
               f'<i style="width:{share.negative:.0%};background:#b23a48"></i></div>')
        score = f"{net * 100:+.0f}" if enough else "too few articles"
        body += (f"<tr><td>{rank if enough else ''}</td><td>{badge(code)}</td>"
                 f"<td><b>{html.escape(BANKS[code][0])}</b></td><td>{n}</td><td>{mix}</td><td>{score}</td></tr>")
    return (top + f'<div class="scroll"><table class="rank"><tr><th>Rank</th><th></th><th>Bank</th><th>Articles</th>'
            f'<th>Positive / neutral / negative</th><th>News tone (-100 to +100)</th></tr>{body}</table></div>')


def headlines(name, year):
    d = bank_news()
    if d is None or not name:
        return None
    code = next(c for c, v in BANKS.items() if v[0] == name)
    d = d[d.bank == code]
    if year != "All years":
        d = d[d.year == year]
    d = d.sort_values("date", ascending=False).head(30)
    return d[["date", "title", "sentiment", "source"]].rename(columns=str.capitalize)


GUIDE = """
### Analyse one headline
1. Open **Analyse a headline** and paste one French headline.
2. Press **Analyse**. You get the sentiment, three probabilities and the words that influenced the result.

### Analyse several headlines
Open **Analyse a list**, put one headline on each line (up to 100) and press **Analyse list**.

### Read the news sentiment dashboard
News tone = share of positive articles minus share of negative articles, times 100.
A bank needs at least 5 articles to be ranked. Pick a bank to read the headlines behind its score.

### What the three results mean
- **Positive:** good news for the company, such as rising profit.
- **Negative:** bad news, such as falling revenue.
- **Neutral:** neither, such as a meeting or an appointment.
"""

ABOUT = """
### Model
Logistic Regression on word and character TF-IDF, trained on 490 French articles labelled automatically by keyword rules.

### Data
2,129 French articles from African Manager and ilboursa. Three classes: positive, neutral, negative.

### Research results (46 test articles)
XLM-R with class weights had the highest macro-F1, 0.363. Logistic Regression, used in this app, had 0.207.
These scores are not reliable because several test labels are wrong.

### Limits
- Training labels are automatic (weak supervision). The test set is small, with one annotator.
- Accuracy on real news is low and the manual test labels are unreliable.
- French only.
- The dashboard counts model predictions on collected articles. It does not rank the financial strength of banks.
- Only headlines naming exactly one bank are counted. Sources: African Manager and ilboursa.
"""

years = ["All years"]
if bank_news() is not None:
    years += sorted(bank_news().year.dropna().unique(), reverse=True)

with gr.Blocks(title="Sahm") as demo:
    gr.HTML(CSS + '<div class="sahm-head"><h1>Sahm</h1>'
            '<p>Sentiment analysis of French financial news about companies listed on the Tunis Stock Exchange</p></div>'
            f'<p class="sahm-note">{NOTE}</p>')
    with gr.Tab("Analyse a headline"):
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(lines=4, label="One headline or article")
                go = gr.Button("Analyse", variant="primary")
                gr.Examples(["BNA Bank annonce un bénéfice semestriel en hausse de 14 %",
                             "TPR : baisse du chiffre d'affaires de 35 %",
                             "Nomination d'un nouveau directeur général à la BIAT",
                             "La BVMT publie son rapport mensuel d'activité"], text)
            with gr.Column():
                card = gr.HTML(EMPTY)
        why = gr.HTML()
        go.click(analyse, text, [card, why])
    with gr.Tab("Analyse a list"):
        many = gr.Textbox(lines=8, label="One headline per line")
        run = gr.Button("Analyse list", variant="primary")
        table = gr.Dataframe(label="Results", interactive=False, wrap=True)
        run.click(batch, many, table)
    with gr.Tab("News sentiment dashboard"):
        year = gr.Dropdown(years, value="All years", label="Year")
        ranking = gr.HTML(dashboard("All years"))
        bank = gr.Dropdown([v[0] for v in BANKS.values()], value=None, label="Read a bank's latest headlines")
        news = gr.Dataframe(interactive=False, wrap=True)
        year.change(dashboard, year, ranking).then(headlines, [bank, year], news)
        bank.change(headlines, [bank, year], news)
    with gr.Tab("How to use"):
        gr.Markdown(GUIDE)
    with gr.Tab("About and limits"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
