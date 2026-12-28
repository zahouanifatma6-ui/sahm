# Re-downloads every URL of the old CSV and rewrites it with the clean parser.
import csv, os, time, requests
from urllib import robotparser
from bs4 import BeautifulSoup
from ilboursa_parse import extract_body, extract_ticker

IN, OUT = "data/raw/ilboursa.csv", "data/raw/ilboursa_clean.csv"
FIELDS = ["url", "title", "text", "date", "ticker", "isin", "lang", "scraped_at"]
UA = "Mozilla/5.0 (student NLP project)"

old = list(csv.DictReader(open(IN, encoding="utf-8")))
done = set()
if os.path.exists(OUT):                       # resume: skip URLs already cleaned
    done = {r["url"] for r in csv.DictReader(open(OUT, encoding="utf-8"))}

rp = robotparser.RobotFileParser("https://www.ilboursa.com/robots.txt")
rp.parse(requests.get("https://www.ilboursa.com/robots.txt", headers={"User-Agent": UA}, timeout=30).text.splitlines())
print("robots.txt allows article pages:", rp.can_fetch(UA, old[0]["url"]))

new_file = not os.path.exists(OUT)
f = open(OUT, "a", newline="", encoding="utf-8")
w = csv.DictWriter(f, fieldnames=FIELDS)
if new_file:
    w.writeheader()

kept = dropped = 0
try:
    for r in old:
        if r["url"] in done:
            continue
        try:
            html = requests.get(r["url"], headers={"User-Agent": UA}, timeout=30).text
            soup = BeautifulSoup(html, "html.parser")
            text = extract_body(soup)
            if len(text) < 50:                # empty or too short: not a real article
                dropped += 1
            else:
                row = {k: r.get(k, "") for k in FIELDS}
                row["text"] = text
                row["ticker"] = extract_ticker(soup)
                w.writerow(row)
                f.flush()
                kept += 1
        except Exception as e:
            print("error", r["url"], e)
        if (kept + dropped) % 50 == 0:
            print("kept", kept, "dropped", dropped)
        time.sleep(1.5)                       # be polite to the website
except KeyboardInterrupt:
    print("\nstopped, run again to resume")
finally:
    f.close()
print("done: kept", kept, "dropped", dropped)
