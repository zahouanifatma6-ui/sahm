"""Collect African Manager finance articles about BVMT-listed companies.

Run from the project root: python src/data/scrape_africanmanager.py
"""
import html
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

API = "https://africanmanager.com/wp-json/wp/v2/posts"
HEADERS = {"User-Agent": "TunisFinSent student project"}
FINANCE_CATEGORY = 9
OUT = Path("data/raw")

# ticker -> regex of names. Matching is case-sensitive to avoid common words.
# Check the tickers against the ones in the ilboursa file, and add missing companies.
COMPANIES = {
    "BIAT": r"BIAT", "BT": r"Banque de Tunisie", "ATB": r"ATB|Arab Tunisian Bank",
    "STB": r"STB", "BNA": r"BNA", "BH": r"BH Bank|BH Assurance|BH Leasing",
    "AB": r"Amen Bank", "TJARI": r"Attijari [Bb]ank", "UIB": r"UIB", "UBCI": r"UBCI",
    "WIFAK": r"Wifak", "TLS": r"Tunisie Leasing", "ATL": r"Arab Tunisian Lease|ATL",
    "HL": r"Hannibal Lease", "CIL": r"Compagnie Internationale de Leasing",
    "PGH": r"Poulina|PGH", "SFBT": r"SFBT", "DH": r"D[ée]lice [Hh]olding",
    "LNDOR": r"Land.?[Oo]r", "CC": r"Carthage Cement",
    "SCB": r"Ciments de Bizerte", "SAH": r"SAH|SAH Lilas", "NBL": r"New Body Line",
    "OTH": r"One ?Tech", "TPR": r"TPR", "SOTUV": r"SOTUVER|Sotuver",
    "ARTES": r"ARTES|Artes", "NAKL": r"Ennakl", "CITY": r"City Cars",
    "UADH": r"UADH", "MNP": r"Monoprix", "MAG": r"Magasin [Gg]énéral",
    "TAIR": r"Tunisair", "UMED": r"Unimed|UNIMED", "ADWYA": r"Adwya",
    "STAR": r"Assurances STAR|STAR Assurances", "AST": r"Astree|Astrée",
    "SITS": r"SITS", "TLNET": r"Telnet", "ASSAD": r"ASSAD|Assad",
    "SOTET": r"SOTETEL|Sotetel", "SMART": r"Smart Tunisie", "AETEC": r"AeTECH",
}
PATTERNS = {t: re.compile(rf"\b(?:{p})\b") for t, p in COMPANIES.items()}


def clean(fragment):
    soup = BeautifulSoup(fragment, "html.parser")
    for tag in soup(["script", "style", "figure"]):
        tag.decompose()
    return " ".join(html.unescape(soup.get_text(" ")).split())


def main_company(title, text):
    """Most mentioned company, with title mentions weighted more."""
    scores = {t: 5 * len(p.findall(title)) + len(p.findall(text))
              for t, p in PATTERNS.items()}
    best = max(scores, key=scores.get)
    # Require a title mention or at least two mentions in the text
    return best if scores[best] >= 2 else None


def fetch_all():
    rows, page, total_pages = [], 1, 1
    while page <= total_pages:
        params = {"categories": FINANCE_CATEGORY, "per_page": 100, "page": page,
                  "_fields": "link,date,title,content"}
        r = requests.get(API, params=params, headers=HEADERS, timeout=60)
        if r.status_code != 200:
            print(f"Stopped at page {page}: HTTP {r.status_code}")
            break
        total_pages = int(r.headers.get("X-WP-TotalPages", page))
        now = datetime.now().isoformat(timespec="seconds")
        for post in r.json():
            rows.append({
                "url": post["link"],
                "title": clean(post["title"]["rendered"]),
                "text": clean(post["content"]["rendered"]),
                "date": post["date"].replace("T", " ")[:16],
                "isin": None, "lang": "fr", "scraped_at": now,
            })
        print(f"page {page}/{total_pages}: {len(rows)} posts")
        page += 1
        time.sleep(2)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    posts = fetch_all()
    posts.to_csv(OUT / "africanmanager_finances_all.csv", index=False)

    posts["ticker"] = [main_company(a, b) for a, b in zip(posts.title, posts.text)]
    kept = posts.dropna(subset=["ticker"]).drop_duplicates("url").drop_duplicates("text")
    kept = kept[["url", "title", "text", "date", "ticker", "isin", "lang", "scraped_at"]]
    kept.to_csv(OUT / "africanmanager_clean.csv", index=False)

    print(f"\nKept {len(kept)} of {len(posts)} articles")
    print(kept.ticker.value_counts().to_string())
