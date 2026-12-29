"""Cleaning and normalization. Raw-ish text goes to the transformer."""
import html
import re
from functools import lru_cache

URL = re.compile(r"https?://\S+|www\.\S+")
TAG = re.compile(r"<[^>]+>")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF]")
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
# Negations and contrast words change sentiment, so they are kept
KEEP = {"ne", "n'", "pas", "non", "sans", "aucun", "aucune", "plus", "moins", "mais", "jamais"}


def clean_basic(text):
    text = TAG.sub(" ", html.unescape(str(text)))
    text = EMOJI.sub(" ", URL.sub(" ", text))
    return " ".join(text.split())


def normalize_arabic(text):
    return re.sub("[أإآ]", "ا", DIACRITICS.sub("", text))


def is_arabic(text):
    letters = [c for c in str(text) if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters) > 0.5


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("fr_core_news_sm", disable=["parser", "ner"])


def preprocess_classic(text):
    """Input for TF-IDF."""
    text = clean_basic(text)
    if is_arabic(text):
        return normalize_arabic(text)
    return " ".join(
        t.lemma_.lower() for t in _nlp()(text)
        if not (t.is_punct or t.is_space) and (t.lower_ in KEEP or not t.is_stop))
