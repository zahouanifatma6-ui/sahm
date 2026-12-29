"""Save each bank's own website icon to app/logos/ for the local demo.

Usage: python get_logos.py
The logos belong to the banks. They stay on this computer (not committed to Git).
"""
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from PIL import Image

SITES = {
    "AB": ["amenbank.com.tn"], "ATB": ["atb.tn", "atb.com.tn"],
    "TJARI": ["attijaribank.com.tn"], "BH": ["bhbank.tn", "bh.com.tn"],
    "BIAT": ["biat.com.tn"], "BNA": ["bna.tn", "bna.com.tn"], "BT": ["bt.com.tn"],
    "STB": ["stb.com.tn"], "UBCI": ["ubci.tn", "ubcinet.net"], "UIB": ["uib.com.tn"],
    "WIFAK": ["wifakbank.com"],
}
OUT = Path("app/logos")
HEADERS = {"User-Agent": "Mozilla/5.0 (student NLP project)"}


def icons(base):
    page = requests.get(base, headers=HEADERS, timeout=20)
    page.raise_for_status()
    soup = BeautifulSoup(page.text, "html.parser")
    links = [l for l in soup.find_all("link", href=True) if "icon" in " ".join(l.get("rel", [])).lower()]
    urls = [urljoin(page.url, l["href"]) for l in links]
    return urls + [urljoin(page.url, "/favicon.ico")]


def best_image(urls):
    found = []
    for url in urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            found.append(Image.open(BytesIO(r.content)).convert("RGBA"))
        except Exception:
            continue  # missing file or a format Pillow cannot read
    return max(found, key=lambda i: i.width, default=None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for code, domains in SITES.items():
        image = None
        for domain in domains:
            try:
                image = best_image(icons(f"https://www.{domain}"))
            except requests.RequestException:
                continue
            if image:
                image.thumbnail((128, 128))
                image.save(OUT / f"{code}.png")
                print(f"OK      {code:6} {domain}")
                break
        if not image:
            missing.append(code)
            print(f"MISSING {code}")
    ignore = Path(".gitignore")
    if "app/logos/" not in ignore.read_text():
        ignore.write_text(ignore.read_text().rstrip() + "\napp/logos/\n")
    print(f"\nSaved {len(SITES) - len(missing)} of {len(SITES)}. Missing banks keep their code badge.")


if __name__ == "__main__":
    main()
