"""
Scraper for ilboursa.com financial news (TunisFinSent project).

Usage (from the repo root):
    pip install requests beautifulsoup4
    python src/data/scrape_ilboursa.py --test                      # check parsing on a few pages first
    python src/data/scrape_ilboursa.py --max-articles 3000         # real run, resumable
    python src/data/scrape_ilboursa.py --tickers SITS TJL SFBT --max-articles 500
    python src/data/scrape_ilboursa.py --seed-urls "<a news list URL you copied from your browser>"

Output: data/raw/ilboursa.csv  (url, title, text, date, ticker, isin, lang, scraped_at)

How it works: starts from seed pages (company news pages + site sections), collects links that look like
articles (/section/some-title_12345), then keeps following article links found on each article page
until --max-articles is reached. Already-saved URLs are skipped, so you can stop and resume.

Be polite: it checks robots.txt, waits between requests and identifies itself. Check the site's terms
before a big run and keep the data for the course project only.
"""
import argparse, csv, os, re, sys, time
from collections import deque
from datetime import datetime
from urllib.parse import urljoin, urlparse
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

BASE = "https://www.ilboursa.com"
USER_AGENT = "Mozilla/5.0 (compatible; Esprit-NLP-student-project; contact: your-email@example.com)"
ARTICLE_RE = re.compile(r"^/(marches|economie|bourse|startup|afrique)/[^/?#]+_\d+/?$")
ISIN_RE = re.compile(r"ISIN\s*:\s*([A-Z]{2}[A-Z0-9]{10})\s*-\s*Ticker\s*:\s*([A-Z0-9]+)")
DATE_RE = re.compile(r"Publi[ée]\s+le\s+(\d{2}/\d{2}/\d{2,4})(?:\s+(\d{1,2}:\d{2}))?")
BOILERPLATE = ("ilboursa arabic version", "la bourse de tunis", "isin :", "publié le", "publie le",
               "soyez le premier", "pour poster un commentaire", "voir tous les sujets", "copyright")
SPAM_WORDS = ("casino", "bonus", "sweepstakes", "slots", "betting", "jackpot", "poker", "free games")
FIELDS = ["url", "title", "text", "date", "ticker", "isin", "lang", "scraped_at"]

DEFAULT_TICKERS = ["SITS", "TJL", "SOMOC", "CC", "SFBT"]  # add more with --tickers (BVMT tickers)
SECTION_SEEDS = [f"{BASE}/", f"{BASE}/bourse/", f"{BASE}/economie/", f"{BASE}/startup/"]


def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "fr,ar;q=0.8,en;q=0.5"})
    return s


def get_robots(session):
    rp = robotparser.RobotFileParser()
    try:
        r = session.get(f"{BASE}/robots.txt", timeout=15)
        rp.parse(r.text.splitlines() if r.ok else [])
    except requests.RequestException:
        rp.parse([])
    return rp


def fetch(session, url, delay, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=20)
            time.sleep(delay)
            if r.status_code == 200:
                r.encoding = r.apparent_encoding or "utf-8"
                return r.text
            if r.status_code in (403, 429):
                print(f"  [{r.status_code}] blocked or rate limited: {url} (waiting)", file=sys.stderr)
                time.sleep(10 * (attempt + 1))
            else:
                return None
        except requests.RequestException as e:
            print(f"  [error] {url}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    return None


def extract_links(html, page_url):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.find_all("a", href=True):
        full = urljoin(page_url, a["href"].split("#")[0])
        p = urlparse(full)
        if p.netloc.endswith("ilboursa.com") and ARTICLE_RE.match(p.path):
            out.append(f"{BASE}{p.path}".rstrip("/"))
    return list(dict.fromkeys(out))


def guess_lang(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return ""
    ar = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return "ar" if ar / len(letters) > 0.3 else "fr"


def parse_article(html, url):
    """Return a dict for an article page, or None if it does not look like an article."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()
    title = ""
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        title = og["content"].strip()
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    if not title and soup.title:
        title = soup.title.get_text(strip=True)

    lines = [l.strip() for l in soup.get_text("\n").splitlines() if l.strip()]
    full_text = "\n".join(lines)
    m_isin = ISIN_RE.search(full_text)
    m_date = DATE_RE.search(full_text)
    if not title or not m_date:
        return None  # not an article page (listing, profile...)

    # body = lines after the title line, up to the "Publié le" line, minus boilerplate
    start = next((i for i, l in enumerate(lines) if title[:40] in l), -1) + 1
    end = next((i for i, l in enumerate(lines) if DATE_RE.search(l)), len(lines))
    body = [l for l in lines[start:end] if not l.lower().startswith(BOILERPLATE)]
    text = " ".join(body).strip()
    if len(text) < 80:
        return None

    d = m_date.group(1)
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            d = datetime.strptime(m_date.group(1), fmt).strftime("%Y-%m-%d")
            break
        except ValueError:
            pass
    return {"url": url, "title": title, "text": text,
            "date": f"{d} {m_date.group(2)}" if m_date.group(2) else d,
            "ticker": m_isin.group(2) if m_isin else "", "isin": m_isin.group(1) if m_isin else "",
            "lang": guess_lang(title + " " + text), "scraped_at": datetime.now().isoformat(timespec="seconds")}


def is_spam(rec):
    blob = (rec["title"] + " " + rec["text"][:300]).lower()
    return any(w in blob for w in SPAM_WORDS)


def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["url"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--seed-urls", nargs="*", default=[])
    ap.add_argument("--max-articles", type=int, default=3000)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--out", default="data/raw/ilboursa.csv")
    ap.add_argument("--test", action="store_true", help="fetch 5 articles, print them, save nothing")
    args = ap.parse_args()

    session = make_session()
    robots = get_robots(session)
    allowed = lambda u: robots.can_fetch(USER_AGENT, u)

    seeds = args.seed_urls + [f"{BASE}/marches/news_valeur.aspx?s={t}" for t in args.tickers] + SECTION_SEEDS
    queue, seen_pages = deque(), set()
    done = set() if args.test else load_done(args.out)
    target = 5 if args.test else args.max_articles

    for s in seeds:
        if not allowed(s):
            print(f"robots.txt disallows {s}, skipped")
            continue
        html = fetch(session, s, args.delay)
        if not html:
            print(f"could not open seed {s}")
            continue
        links = extract_links(html, s)
        print(f"seed {s}: {len(links)} article links")
        queue.extend(l for l in links if l not in done)
    if not queue:
        print("\nNo article links found. Open ilboursa in your browser, copy the URL of a page that lists news, "
              "and run again with --seed-urls <that URL>.")
        return

    if not args.test:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new_file = args.test or not os.path.exists(args.out)
    f = None if args.test else open(args.out, "a", newline="", encoding="utf-8")
    writer = None
    if f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

    saved = skipped = 0
    try:
        while queue and saved < target:
            url = queue.popleft()
            if url in seen_pages or url in done:
                continue
            seen_pages.add(url)
            if not allowed(url):
                continue
            html = fetch(session, url, args.delay)
            if not html:
                continue
            for l in extract_links(html, url):          # follow related/latest article links
                if l not in seen_pages and l not in done:
                    queue.append(l)
            rec = parse_article(html, url)
            if not rec or is_spam(rec):
                skipped += 1
                continue
            saved += 1
            if args.test:
                print(f"\n[{saved}] {rec['title']}\n    date={rec['date']} ticker={rec['ticker']} lang={rec['lang']} "
                      f"chars={len(rec['text'])}\n    {rec['text'][:200]}...")
            else:
                writer.writerow(rec)
                f.flush()
                if saved % 50 == 0:
                    print(f"saved {saved} (skipped {skipped}, queue {len(queue)})")
    except KeyboardInterrupt:
        print("\nstopped, progress is saved; run again to resume")
    finally:
        if f:
            f.close()
    print(f"\ndone: {saved} articles saved, {skipped} pages skipped (not articles or spam)")


if __name__ == "__main__":
    main()