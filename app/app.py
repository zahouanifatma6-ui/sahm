"""SAHM demo: headline analysis, batch analysis, bank news dashboard and user guide.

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
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer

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
    everything = d
    if year != "All years":
        d = d[d.year == year]
    rows = []
    for code, g in d.groupby("bank"):
        share = g.sentiment.value_counts(normalize=True).reindex(CLASSES, fill_value=0)
        rows.append((len(g) >= MIN_NEWS, share.positive - share.negative, len(g), code, share))
    rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    share = d.sentiment.value_counts(normalize=True).reindex(CLASSES, fill_value=0)

    counts = (everything.dropna(subset=["year"]).groupby(["year", "sentiment"]).size()
              .unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0).sort_index())
    cards = ""
    for icon, color, value, label, series in [
            ("📄", "#3b82f6", len(d), "articles analysed", counts.sum(axis=1)),
            ("🏛️", "#14b8a6", d.bank.nunique(), "banks detected", everything.groupby("year").bank.nunique()),
            ("😊", COLORS["positive"], f"{share.positive:.0%}", "predicted positive", counts.positive),
            ("😐", COLORS["neutral"], f"{share.neutral:.0%}", "predicted neutral", counts.neutral),
            ("☹️", COLORS["negative"], f"{share.negative:.0%}", "predicted negative", counts.negative)]:
        cards += (f'<div style="border-color:{color}"><i style="background:{color}">{icon}</i>'
                  f'<span><b>{value}</b>{label}</span>{spark(list(series), color)}</div>')

    p, n = share.positive * 100, (share.positive + share.neutral) * 100
    legend = "".join(f'<p><em style="background:{COLORS[c]}"></em>{c.title()} <b>{share[c]:.0%}</b></p>'
                     for c in ("positive", "neutral", "negative"))
    donut = (f'<div class="card"><h3>📊 Overall sentiment ({year.lower()})</h3><div class="mixbox">'
             f'<div class="donut" style="background:conic-gradient(#35a67f 0 {p}%,#d4a63c {p}% {n}%,#d4596a {n}% 100%)">'
             f'<span>{share.positive:.0%}</span></div><div class="legend">{legend}</div></div></div>')

    chart = ""
    if len(counts) > 1:
        top = max(int(counts.to_numpy().max()), 1)
        x = lambda i: 30 + i * 360 / (len(counts) - 1)
        y = lambda v: 160 - v / top * 140
        for f in (0, .25, .5, .75, 1):
            chart += (f'<line x1="30" x2="390" y1="{y(top * f):.0f}" y2="{y(top * f):.0f}" stroke="#24407a"/>'
                      f'<text x="0" y="{y(top * f) + 4:.0f}">{top * f:.0f}</text>')
        for c in ("positive", "neutral", "negative"):
            pts = [(x(i), y(v)) for i, v in enumerate(counts[c])]
            chart += (f'<polyline fill="none" stroke="{COLORS[c]}" stroke-width="2" points="'
                      + " ".join(f"{a:.0f},{b:.0f}" for a, b in pts) + '"/>'
                      + "".join(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="3" fill="{COLORS[c]}"/>' for a, b in pts))
        chart += "".join(f'<text x="{x(i) - 11:.0f}" y="178">{v}</text>' for i, v in enumerate(counts.index) if (len(counts) - 1 - i) % 2 == 0)
    lines = (f'<div class="card"><h3>🏛️ Bank articles per year</h3><svg class="chart" viewBox="0 0 405 185">{chart}</svg>'
             '<p>🟢 Positive 🟡 Neutral 🔴 Negative</p></div>')

    body, rank = "", 0
    for enough, net, n_art, code, sh in rows:
        rank += enough
        mix = "".join(f'<i style="width:{sh[c]:.0%};background:{COLORS[c]}"></i>' for c in ("positive", "neutral", "negative"))
        score = f"{net * 100:+.0f}" if enough else "too few articles"
        body += (f"<tr><td>{rank if enough else ''}</td><td>{badge(code)}</td><td><b>{html.escape(BANKS[code][0])}</b></td>"
                 f'<td>{n_art}</td><td><div class="mix">{mix}</div></td><td>{score}</td></tr>')
    table = ('<div class="card scroll"><h3>🏆 Bank ranking by news tone</h3><table class="rank"><tr><th>Rank</th><th></th>'
             f'<th>Bank</th><th>Articles</th><th>Sentiment</th><th>News tone (-100 to +100)</th></tr>{body}</table></div>')

    facts = []
    if rows:
        best = share.idxmax()
        most = max(rows, key=lambda r: r[2])
        facts = [f"Most articles are predicted {best} ({share[best]:.0%}).",
                 f"{BANKS[most[3]][0]} has the most articles ({most[2]})."]
        if rows[0][0]:
            facts.append(f"{BANKS[rows[0][3]][0]} has the highest news tone ({rows[0][1] * 100:+.0f}, {rows[0][2]} articles).")
        facts.append("These are predictions from a weak model, not a financial ranking.")
    tips = ('<div class="card"><h3>💡 Key insights</h3>' + "".join(f"<p>✅ {html.escape(f)}</p>" for f in facts) + "</div>")
    return (f'<div class="kpis">{cards}</div><div class="grid">{donut}{lines}</div>'
            f'<div class="grid wide">{table}{tips}</div>')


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
Open **Batch analysis**, put one headline on each line (up to 100) and press **Analyse list**.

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


DEFINITIONS = '\n### How the headline figures are calculated\n- **Articles in the corpus:** rows in the collected dataset.\n- **Bank news:** articles whose headline names exactly one of the 11 banks, excluding market-wide news.\n- **Predicted positive:** share of bank news that Logistic Regression labels positive (title and article text).\n- **News tone:** (share positive - share negative) x 100.\n\nThese are model predictions, not verified facts, and may include articles used in training.\n'

ICONS = {"positive": "✅", "neutral": "➖", "negative": "🔻"}
MEANING = {"positive": "The model reads this as favourable news for the company.",
           "neutral": "The model reads this as neither good nor bad news.",
           "negative": "The model reads this as unfavourable news for the company."}
SAMPLES = ["BNA Bank annonce un bénéfice semestriel en hausse de 14 %",
           "TPR : baisse du chiffre d'affaires de 35 %",
           "Nomination d'un nouveau directeur général à la BIAT",
           "La BVMT publie son rapport mensuel d'activité"]
LOGO = ('<div class="logo"><svg viewBox="0 0 64 48" width="78"><g fill="#f28c28"><rect x="8" y="30" width="9" height="16"/>'
        '<rect x="23" y="22" width="9" height="24"/><rect x="38" y="14" width="9" height="32"/></g>'
        '<path d="M5 26L50 5M39 4h13v12" fill="none" stroke="#f28c28" stroke-width="4"/></svg>'
        '<b>SAHM</b><small>NLP for Tunisian<br>Financial Markets</small></div>')


def picture(name):
    path = Path(__file__).parent / "assets" / name
    if not path.exists():
        return "none"
    return "url(data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() + ")"


def analyse_card(text):
    _, why = analyse(text)
    if not why:
        return EMPTY, ""
    proba = dict(zip(CLASSES, predict([" ".join(text.split())])[0]))
    best = max(proba, key=proba.get)
    bars = "".join(f'<div class="line"><span>{c.title()}</span><div class="bar"><i style="width:{proba[c]:.0%};'
                   f'background:{COLORS[c]}"></i></div><span>{proba[c]:.0%}</span></div>'
                   for c in ("positive", "neutral", "negative"))
    return (f'<div class="card result" style="border-color:{COLORS[best]}"><h3>{ICONS[best]} Prediction result</h3>'
            f'<div class="head"><span class="pill" style="background:{COLORS[best]}">{best.title()}</span>'
            f'<div><b>{proba[best]:.0%}</b>model confidence, not certainty</div></div>{bars}'
            f'<p>💡 {MEANING[best]}</p></div>'), why


def spark(values, color):
    if len(values) < 2:
        return ""
    low, span = min(values), (max(values) - min(values)) or 1
    pts = " ".join(f"{i * 80 / (len(values) - 1):.0f},{30 - (v - low) / span * 26:.0f}" for i, v in enumerate(values))
    return f'<svg width="80" height="32"><polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/></svg>'


def yearly():
    d = bank_news()
    if d is None:
        return []
    out = []
    for y, g in d.dropna(subset=["year"]).groupby("year"):
        if len(g) >= MIN_NEWS:
            s = g.sentiment.value_counts(normalize=True).reindex(CLASSES, fill_value=0)
            out.append((y, len(g), g.bank.nunique(), s))
    return out


def hero():
    d, ys, cards = bank_news(), yearly(), ""
    if d is not None and len(d):
        share = d.sentiment.value_counts(normalize=True).reindex(CLASSES, fill_value=0)
        for icon, color, value, label, series in [
                ("📄", "#3b82f6", f"{len(pd.read_csv(PROC / 'corpus.csv')):,}", "articles in the corpus", [y[1] for y in ys]),
                ("🏛️", "#35a67f", d.bank.nunique(), "banks detected", [y[2] for y in ys]),
                ("😊", "#6aaa3a", f"{share.positive:.0%}", "predicted positive (bank news)", [y[3].positive for y in ys]),
                ("📈", "#f28c28", f"{(share.positive - share.negative) * 100:+.0f}", "news tone (bank news)",
                 [y[3].positive - y[3].negative for y in ys])]:
            cards += (f'<div><i style="background:{color}">{icon}</i><span><b>{value}</b>{label}</span>'
                      f'{spark(series, color)}</div>')
    return (f'<div class="topbar"><span>🟢 <b>SAHM</b> • Financial news sentiment analysis</span><span class="chip">SAHM Research Prototype</span></div>'
            f'<div class="hero" style="background-image:linear-gradient(90deg,rgba(8,20,45,.96) 35%,rgba(8,20,45,.15)),'
            f'{picture("banner.jpg")}"><h1><em>AI-powered</em> sentiment analysis<br>of French financial news covering companies<br>'
            f'listed on the <u>Tunis Stock Exchange</u>.</h1><div class="quote">Understand the news.</div></div>'
            f'<!--K--><div class="kpis">{cards}</div>')


def examples_card():
    proba = predict(SAMPLES)
    rows = "".join(f'<li><span>{html.escape(t)}</span><span class="tag" style="background:{COLORS[CLASSES[i]]}">'
                   f'{CLASSES[i].title()}</span></li>' for t, i in zip(SAMPLES, proba.argmax(1)))
    return f'<div class="card"><h3>📚 Example analyses</h3><ul class="ex">{rows}</ul></div>'


def trend():
    ys = yearly()
    if len(ys) < 2:
        return '<div class="card">Not enough dated articles for a trend.</div>'
    x = lambda i: 36 + i * 340 / (len(ys) - 1)
    svg = "".join(f'<line x1="36" x2="376" y1="{150 - p * 130:.0f}" y2="{150 - p * 130:.0f}" stroke="#24407a"/>'
                  f'<text x="0" y="{154 - p * 130:.0f}">{p:.0%}</text>' for p in (0, .25, .5, .75, 1))
    for c in ("positive", "neutral", "negative"):
        pts = [(x(i), 150 - y[3][c] * 130) for i, y in enumerate(ys)]
        svg += (f'<polyline fill="none" stroke="{COLORS[c]}" stroke-width="2" points="'
                + " ".join(f"{a:.0f},{b:.0f}" for a, b in pts) + '"/>'
                + "".join(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="3" fill="{COLORS[c]}"/>' for a, b in pts))
    step = max(1, len(ys) // 6)
    svg += "".join(f'<text x="{x(i) - 12:.0f}" y="170">{y[0]}</text>' for i, y in enumerate(ys) if (len(ys) - 1 - i) % step == 0)
    return (f'<div class="card"><h3>📊 Sentiment overview by year</h3><svg class="chart" viewBox="0 0 400 178">{svg}</svg>'
            '<p>🟢 Positive 🟡 Neutral 🔴 Negative<br><small>Model predictions on bank news.</small></p></div>')


STYLE = """<style>
:root,.dark,.gradio-container{--body-background-fill:#08142d;--background-fill-primary:#08142d;--background-fill-secondary:#102248;
--block-background-fill:#102248;--block-label-background-fill:#102248;--input-background-fill:#08142d;--border-color-primary:#24407a;
--body-text-color:#e8eefc;--body-text-color-subdued:#9fb0d0;--block-label-text-color:#9fb0d0;--block-title-text-color:#9fb0d0;
--button-primary-background-fill:#f28c28;--button-primary-background-fill-hover:#ff9f40;--button-primary-text-color:#fff;
--button-secondary-background-fill:#14295a;--button-secondary-text-color:#e8eefc;--color-accent:#f28c28;
--table-even-background-fill:#102248;--table-odd-background-fill:#14295a;--table-text-color:#e8eefc}
body,gradio-app,.gradio-container{background:#08142d!important;color:#e8eefc}
.gradio-container .prose *{color:inherit} footer{display:none!important}
#menu{background:#0b1b3d;border-radius:14px;padding:14px;gap:8px}
#menu button{justify-content:flex-start;background:transparent;border:0;color:#e8eefc}
#menu button:hover,#menu button:focus{background:#f28c28;color:#fff}
.logo{text-align:center}.logo b{display:block;font-size:2.4rem;color:#fff}.logo svg{margin:auto}
.side{height:420px;background-size:cover;background-position:58% center;border-radius:12px;display:flex;align-items:flex-end}
.side span{width:100%;padding:14px;text-align:center;background:rgba(8,20,45,.85);border-bottom:3px solid #f28c28}
#pages [role=tablist],#pages .tab-wrapper{display:none!important}
.topbar{display:flex;justify-content:space-between;padding:4px 2px 10px}.chip{background:#14295a;border-radius:20px;padding:4px 14px}
.hero{position:relative;background-size:cover;background-position:center;border-radius:14px;padding:30px}
.hero h1{color:#fff!important;font-size:1.8rem;line-height:1.35;margin:0}
.gradio-container .hero em,.gradio-container .hero u{font-style:normal;text-decoration:none;font-weight:800}
.gradio-container .hero u{color:#f28c28}
.quote{position:absolute;right:20px;bottom:20px;background:rgba(8,20,45,.85);padding:14px 20px;border-radius:12px;font-style:italic;border-bottom:3px solid #f28c28}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-top:12px}
.kpis>div{flex:1;min-width:220px;display:flex;align-items:center;gap:12px;background:#102248;border:1px solid #24407a;border-radius:12px;padding:14px}
.kpis i{width:52px;height:52px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-style:normal;flex:none}
.kpis span{flex:1}.kpis b{display:block;font-size:1.6rem}
.card,.panel,.stats>div{background:#102248;border:1px solid #24407a;border-radius:12px;padding:18px}
.donut span{background:#102248}.card h3{margin-top:0}
.result{border-width:2px}.head{display:flex;gap:24px;align-items:center;margin-bottom:12px}.head b{display:block;font-size:2.2rem}
.pill{font-size:1.6rem;font-weight:700;padding:10px 40px;border-radius:10px;color:#fff}
.line{display:flex;gap:10px;align-items:center}.line span{width:70px}.line .bar{flex:1;margin:6px 0}
.ex{list-style:none;padding:0;margin:0}.ex li{display:flex;justify-content:space-between;gap:10px;padding:10px 0;border-bottom:1px solid #24407a}
.tag{align-self:center;border-radius:8px;padding:3px 10px;color:#fff;font-size:.85rem}
.chart text{fill:#9fb0d0;font-size:10px}
.foot{display:flex;justify-content:space-between;flex-wrap:wrap;border-top:1px solid #24407a;padding-top:10px}
.grid{display:grid;grid-template-columns:1fr 1.3fr;gap:12px;margin-top:12px}.grid.wide{grid-template-columns:2.4fr 1fr}
.kpis>div{min-width:170px}.mixbox{display:flex;gap:24px;align-items:center;justify-content:center;flex-wrap:wrap}
.legend em{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}.legend b{margin-left:16px}
.gradio-container .rank{border:0}.gradio-container .rank tr,.gradio-container .rank td,.gradio-container .rank th{border-left:0!important;border-right:0!important}
@media(max-width:1000px){.grid,.grid.wide{grid-template-columns:1fr}}

body.day,body.day .gradio-container,body.day .dark{--body-background-fill:#fff;--background-fill-primary:#fff;
--background-fill-secondary:#f4f6fb;--block-background-fill:#f4f6fb;--block-label-background-fill:#f4f6fb;
--input-background-fill:#fff;--border-color-primary:#d5dcea;--body-text-color:#0f1b36;--body-text-color-subdued:#51607d;
--block-label-text-color:#51607d;--block-title-text-color:#51607d;--button-secondary-background-fill:#e7ecf7;
--button-secondary-text-color:#0f1b36;--table-even-background-fill:#fff;--table-odd-background-fill:#f4f6fb;--table-text-color:#0f1b36}
body.day,body.day gradio-app,body.day .gradio-container{background:#fff!important;color:#0f1b36!important}
body.day #menu,body.day .card,body.day .panel,body.day .stats>div,body.day .kpis>div,body.day .chip{background:#f4f6fb}
body.day .donut span{background:#f4f6fb}
body.day #menu button,body.day .logo b,body.day .kpis b{color:#0f1b36}
body.day #menu button:hover,body.day #menu button:focus{color:#fff}
body.day .side span,body.day .quote,body.day .pill,body.day .tag,body.day .badge,body.day .kpis i{color:#fff!important}
body.day img.badge{background:#fff}
body.day .rank td,body.day .rank th,body.day .ex li{border-color:#d5dcea!important}
body.day .chart text{fill:#51607d}
</style>"""

def plain(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    return " ".join("".join(c for c in t if not unicodedata.combining(c)).replace("’", "'").split())


def numbers(t):
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", t)}


STOP = set("le la les un une de des du d l a au aux en et ou est son sa ses sur pour par dans que qui".split())


def words(t):
    return set(re.findall(r"\w+", plain(t))) - STOP


@lru_cache(maxsize=1)
def search_index():
    path = PROC / "corpus.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path).dropna(subset=["title", "text"]).reset_index(drop=True)
    docs = [plain(a + ". " + b) for a, b in zip(d.title, d.text)]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    return d, docs, vec, vec.fit_transform(docs)


def find_source(phrase):
    index = search_index()
    wanted = words(phrase)
    if index is None or len(wanted) < 3:
        return '<div class="card">Write a full French phrase (at least 3 meaningful words).</div>'
    d, docs, vec, matrix = index
    scores = (matrix @ vec.transform([plain(phrase)]).T).toarray().ravel()
    found = []
    for i in scores.argsort()[::-1][:20]:
        if scores[i] <= 0:
            break
        exact = plain(phrase) in docs[i]
        cover = len(wanted & words(docs[i])) / len(wanted)
        missing = numbers(phrase) - numbers(docs[i])
        found.append((exact, not missing, cover, scores[i], i, missing))
    found.sort(key=lambda r: r[:4], reverse=True)
    if not found or found[0][2] < 0.6:
        verdict, color = "Not found in our collected articles. This does not mean it is false.", "#d4596a"
    elif found[0][0]:
        verdict, color = "Exact phrase found in a collected article.", "#35a67f"
    elif not found[0][1]:
        verdict, color = "Similar article found, but some figures are NOT in it. Check carefully.", "#d4a63c"
    else:
        verdict, color = "Similar article found with these figures. Read it to confirm the meaning.", "#d4a63c"
    out = f'<div class="card" style="border-color:{color};border-width:2px"><h3>{verdict}</h3></div>'
    for exact, _, cover, _, i, missing in [r for r in found if r[2] >= 0.6][:5]:
        r = d.iloc[i]
        url = str(r.get("url", ""))
        link = (f'<a href="{html.escape(url)}" target="_blank" rel="noopener">Open the original article</a>'
                if url.startswith("http") else "No link stored")
        note = "all figures present" if numbers(phrase) else "no figures to check"
        if missing:
            note = "figures not found: " + ", ".join(sorted(missing))
        out += (f'<div class="card" style="margin-top:10px"><b>{html.escape(str(r.title))}</b>'
                f'<p>Source: <b>{html.escape(str(r.get("source", "unknown")))}</b> • Date: {html.escape(str(r.get("date", "")))}</p>'
                f'<p>{"Exact phrase" if exact else f"{cover:.0%} of the words found"} • {note}</p>{link}</div>')
    return out + ("<p><small>This searches only our collected articles. It shows where a phrase appears, "
                  "not whether the claim is true. The 60% word threshold was chosen by hand and not tested.</small></p>")


UP = {"hausse", "progression", "augmentation", "croissance", "progresse", "augmente", "bond"}
DOWN = {"baisse", "recul", "repli", "diminution", "chute", "recule", "diminue"}


def box(color, title, body):
    return f'<div class="card" style="border:2px solid {color};margin-bottom:10px"><h3>{title}</h3>{body}</div>'


def check_sentence(text):
    text = " ".join(text.split())
    if text and search_index() is None:
        sentiment, why = analyse_card(text)
        note = box("#d4a63c", "No article data here",
                   "<p>The source cannot be checked. Collect the articles first (see README).</p>")
        return note + sentiment, why
    index, wanted = search_index(), words(text)
    if index is None or len(wanted) < 3:
        return box("#d4a63c", "Write a full French sentence", "<p>At least 3 meaningful words.</p>"), ""
    d, docs, vec, matrix = index
    scores = (matrix @ vec.transform([plain(text)]).T).toarray().ravel()
    best = None
    for i in scores.argsort()[::-1][:20]:
        r = d.iloc[i]
        for part in [str(r.title)] + re.split(r"(?<=[.!?])\s+|\n+", str(r.text)):
            found = words(part)
            cover = len(wanted & found) / len(wanted)
            direction = not ((wanted & UP and found & DOWN and not found & UP) or
                             (wanted & DOWN and found & UP and not found & DOWN))
            key = (cover >= 0.6, numbers(text) <= numbers(part), direction, cover)
            if scores[i] > 0 and (best is None or key > best[0]):
                best = (key, r, part)
    if best is None or not best[0][0]:
        return box("#d4596a", "This sentence is not in my data",
                   "<p>No collected article contains it, so it cannot be checked. This does not mean it is false.</p>"), ""
    (_, figures, direction, _), r, part = best
    url = str(r.get("url", ""))
    link = (f'<p><a href="{html.escape(url)}" target="_blank" rel="noopener">Open the article</a></p>'
            if url.startswith("http") else "")
    source = box("#3b82f6", "1. Found in my data",
                 f'<p><b>{html.escape(str(r.title))}</b></p><p>Source: <b>{html.escape(str(r.get("source", "unknown")))}</b>'
                 f' • Date: {html.escape(str(r.get("date", "")))}</p><p>« {html.escape(part)} »</p>{link}')
    sentiment, why = analyse_card(text)
    if not direction:
        check = box("#d4596a", "3. Not correct according to this source", "<p>The article says the opposite direction.</p>")
    elif not figures:
        check = box("#d4a63c", "3. Not confirmed", "<p>The figures are not in the matching sentence.</p>")
    else:
        check = box("#35a67f", "3. Matches the source",
                    "<p>Same subject words and figures. Read the sentence above to confirm the meaning.</p>")
    color = "#35a67f" if direction and figures else "#d4a63c" if direction else "#d4596a"
    source = source.replace("<h3>", f'<h3><span class="dot" style="background:{color}"></span>', 1)
    return source + "<h3>2. Positive or negative?</h3>" + sentiment + check, why


PREMIUM = """<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap');
body .gradio-container{--bg:#091122;--panel:#101b33;--soft:#16233f;--line:#223355;--ink:#eaf0fb;--mute:#96a7c6;--gold:#eea247;
 --body-background-fill:var(--bg);--background-fill-primary:var(--bg);--block-background-fill:var(--panel);--input-background-fill:var(--bg);
 --border-color-primary:var(--line);--button-secondary-background-fill:var(--soft);font-family:'Source Sans 3',system-ui,sans-serif!important}
body.day .gradio-container{--bg:#f5f7fb;--panel:#ffffff;--soft:#e9eef8;--line:#d8e0ee;--ink:#101c36;--mute:#56657f;--gold:#b86e14;
 --button-secondary-text-color:#101c36}
body,body gradio-app,body .gradio-container{background:#091122!important}
body.day,body.day gradio-app,body.day .gradio-container{background:#f5f7fb!important}
.gradio-container h1,.gradio-container h3,.kpis b,.head b,.pill,.logo b{font-family:'Sora',system-ui,sans-serif!important;letter-spacing:-.01em}

body #menu{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:18px 12px;position:sticky;top:12px;align-self:flex-start;gap:4px}
body #menu button{color:var(--ink);border-radius:10px;border-left:3px solid transparent;box-shadow:none;font-weight:600;padding:11px 14px}
body #menu button:hover,body #menu button:focus-visible{background:var(--soft);border-left-color:var(--gold);color:var(--ink)}
body.day #menu button:hover,body.day #menu button:focus-visible{color:var(--ink)}
.side{border-radius:14px;height:300px;margin-top:10px}

.topbar{border-bottom:1px solid var(--line);margin-bottom:14px;padding-bottom:12px}
body .chip{background:var(--soft);border:1px solid var(--line)}
.hero{border-radius:20px;padding:48px 40px;border:1px solid var(--line);border-bottom:3px solid var(--gold)}
.gradio-container .hero h1{font-size:clamp(1.5rem,2.6vw,2.4rem);line-height:1.3;max-width:24em}
.quote{display:none}

body .kpis>div{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px}
.kpis i{border-radius:14px}
.kpis b{font-size:2rem;font-variant-numeric:tabular-nums;line-height:1.15}
.kpis span{color:var(--mute)}
body .card,body .panel{background:var(--panel);border-color:var(--line);border-radius:16px;padding:22px}
body.day .card,body.day .kpis>div{box-shadow:0 6px 24px rgba(20,40,80,.07)}
.result{border-width:2px}
.head b{font-size:2.8rem;font-variant-numeric:tabular-nums}
.pill{border-radius:12px}
.bar{height:8px}.bar i{transition:width .5s ease}

.gradio-container textarea{font-size:1.1rem!important;border-radius:12px!important;line-height:1.6}
.gradio-container textarea:focus{border-color:var(--gold)!important;box-shadow:0 0 0 3px rgba(238,162,71,.25)!important}
.gradio-container button.primary{background:#eea247;color:#14100a;border:0;border-radius:12px;font-weight:700}
.gradio-container button.primary:hover{filter:brightness(1.08)}
.gradio-container button:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
.text mark{padding:3px 6px;border-radius:6px}
.gradio-container .rank th{color:var(--mute);font-weight:600}
.rank tr:hover td{background:var(--soft)}
.foot{color:var(--mute);font-size:.9rem;margin-top:18px}
@media(max-width:800px){body #menu{position:static}.hero{padding:24px}.side{display:none}}
@media(prefers-reduced-motion:reduce){.bar i{transition:none}}
/* polish */
body #menu{min-width:232px!important}
body #menu button{justify-content:flex-start!important;text-align:left;white-space:nowrap;font-size:.98rem;width:100%}
.logo b{font-size:2rem}.logo small{color:var(--mute)}
.side{height:220px}
@media(max-height:850px){.side{display:none}body #menu{position:static}}

body .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}
body .kpis>div{display:grid;grid-template-columns:auto 1fr;grid-template-areas:"icon spark" "text text";align-items:center;gap:14px;min-width:0}
.kpis i{grid-area:icon;width:42px;height:42px;font-size:1.2rem}
.kpis svg{grid-area:spark;justify-self:end}
.kpis span{grid-area:text}
.kpis b{color:var(--ink)}

.result h3{font-size:1.05rem;color:var(--mute)}
.head{flex-wrap:wrap}
.pill{padding:12px 30px}
.line{margin:4px 0}.line span:last-child{text-align:right;width:48px;font-variant-numeric:tabular-nums}

#why h3{font-size:1.25rem;margin:8px 0}
#why .text{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px 22px;line-height:2.4}
#why p{color:var(--mute)}
#why .rank{background:var(--panel);border-radius:12px;font-variant-numeric:tabular-nums;display:block;max-height:320px;overflow:auto}
#why .rank tbody{display:table;width:100%}
@media(max-width:800px){.hero{padding:20px}.topbar{flex-wrap:wrap;gap:8px}.head b{font-size:2.2rem}}
/* final */
body #menu .side{display:flex!important;height:140px;margin-top:14px}
body #menu .side span{font-size:.85rem;padding:8px}
.gradio-container .rank{border:0!important}
.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}
</style>"""

years = ["All years"]
if bank_news() is not None:
    years += sorted(bank_news().year.dropna().unique(), reverse=True)

with gr.Blocks(title="SAHM", fill_width=True) as demo:
    gr.HTML(CSS + STYLE + PREMIUM)
    with gr.Row():
        with gr.Column(scale=1, min_width=210, elem_id="menu"):
            gr.HTML(LOGO)
            mode = gr.Button("☀️ Day mode", elem_id="mode")
            mode.click(None, None, None, js="() => { const day = document.body.classList.toggle('day'); document.getElementById('mode').textContent = day ? '🌙 Night mode' : '☀️ Day mode'; }")
            nav = [(gr.Button(label), page) for label, page in [
                ("🏠 Home", "home"), ("🔍 Analyse a headline", "home"), ("☰ Batch analysis", "list"),
                ("📊 Dashboard", "dash"), ("🧾 Source check", "source"), ("ℹ️ About", "about")]]
            gr.HTML(f'<div class="side" style="background-image:{picture("side.jpg")}">'
                    '<span>AI for smarter<br>financial insights</span></div>')
        with gr.Column(scale=5):
            gr.HTML(hero().split("<!--K-->")[0])
            with gr.Tabs(elem_id="pages") as pages:
                with gr.Tab("Home", id="home"):
                    gr.HTML(hero().split("<!--K-->")[1])
                    with gr.Row():
                        with gr.Column():
                            text = gr.Textbox(lines=2, label="⚡ Analyse a headline")
                            with gr.Row():
                                go = gr.Button("▶ Analyse", variant="primary")
                                reset = gr.Button("↻ Reset")
                            card = gr.HTML(EMPTY)
                            gr.Examples(SAMPLES, text)
                    why = gr.HTML(elem_id="why")
                    with gr.Row():
                        with gr.Column():
                            gr.HTML(examples_card())
                        with gr.Column():
                            gr.HTML(trend())
                    go.click(check_sentence, text, [card, why])
                    reset.click(lambda: ("", EMPTY, ""), None, [text, card, why])
                with gr.Tab("List", id="list"):
                    many = gr.Textbox(lines=8, label="One headline per line")
                    run = gr.Button("Analyse list", variant="primary")
                    table = gr.Dataframe(headers=["Headline", "Sentiment", "Confidence"], label="Results", interactive=False, wrap=True)
                    run.click(batch, many, table)
                with gr.Tab("Dashboard", id="dash"):
                    year = gr.Dropdown(years, value="All years", label="Year")
                    ranking = gr.HTML(dashboard("All years"))
                    bank = gr.Dropdown([v[0] for v in BANKS.values()], value=None, label="Read a bank's latest headlines")
                    news = gr.Dataframe(headers=["Date", "Title", "Sentiment", "Source"], interactive=False, wrap=True)
                    year.change(dashboard, year, ranking).then(headlines, [bank, year], news)
                    bank.change(headlines, [bank, year], news)
                with gr.Tab("Source check", id="source"):
                    claim = gr.Textbox(lines=2, label="Write a phrase to find its article and source")
                    check = gr.Button("Find the source", variant="primary")
                    result = gr.HTML()
                    check.click(find_source, claim, result)
                with gr.Tab("About", id="about"):
                    gr.Markdown(GUIDE + ABOUT + DEFINITIONS)
            gr.HTML(f'<div class="foot"><span>ℹ️ {NOTE}</span><span>🎓 SAHM • NLP Project • 2026</span></div>')
    for button, page in nav:
        button.click(lambda p=page: gr.Tabs(selected=p), None, pages)

if __name__ == "__main__":
    demo.launch()
