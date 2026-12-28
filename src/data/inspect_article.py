# Saves the raw HTML of 2 articles and prints where the article body, menu and company links sit.
import csv, requests
from bs4 import BeautifulSoup

rows = list(csv.DictReader(open("data/raw/ilboursa.csv", encoding="utf-8")))
# one oldest and one newest article (dates sort as text)
rows = sorted(rows, key=lambda r: r["date"])
picks = [rows[0], rows[-1]]

def chain(node, n=6):
    """Print the tag / id / class of the n parents of a node, with their text length."""
    for _ in range(n):
        node = node.parent
        if node is None:
            break
        print("   <%s id=%r class=%r> text_len=%d" % (
            node.name, node.get("id"), node.get("class"), len(node.get_text(" ", strip=True))))

for i, r in enumerate(picks):
    url = r["url"]
    print("\n=== ARTICLE", i, url, "| date:", r["date"])
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (student NLP project)"}, timeout=30).text
    open("data/debug/article%d.html" % i, "w", encoding="utf-8").write(html)
    soup = BeautifulSoup(html, "html.parser")

    h1 = soup.find("h1")
    print("h1:", h1.get_text(strip=True) if h1 else None)
    if h1:
        print("parents of h1:")
        chain(h1)

    menu = soup.find(string=lambda s: s and "Ajouter ilBoursa" in s)
    print("menu text found:", bool(menu))
    if menu:
        print("parents of menu text:")
        chain(menu.parent, 4)

    print("first 5 <p> and their parent:")
    for p in soup.find_all("p")[:5]:
        par = p.parent
        print("   ", p.get_text(strip=True)[:80], "| parent:", par.name, par.get("id"), par.get("class"))

    print("company links:")
    seen = 0
    for a in soup.find_all("a", href=True):
        if "societe" in a["href"] or "news_valeur" in a["href"]:
            print("   ", a["href"], "|", a.get_text(strip=True)[:40])
            seen += 1
            if seen == 10:
                break
