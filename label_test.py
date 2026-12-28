"""Blind re-labelling of the test set: old labels and predictions are never shown.

Usage: python label_test.py YOUR_NAME
"""
import sys

import pandas as pd

from src.config import LABELS, PROC

KEYS = {"g": "positive", "b": "negative", "m": "neutral", "s": "skip"}

if len(sys.argv) != 2:
    sys.exit("Usage: python label_test.py YOUR_NAME")
out = LABELS / f"test_v2_{sys.argv[1]}.csv"
test = pd.read_csv(PROC / "test.csv")[["url", "ticker", "title", "text"]]
test = test.sample(frac=1, random_state=7).reset_index(drop=True)
LABELS.mkdir(parents=True, exist_ok=True)
done = pd.read_csv(out).to_dict("records") if out.exists() else []
seen = {r["url"] for r in done}

print("g=good  b=bad  m=neutral  s=skip | t=show text  q=quit  (then Enter)")
for _, row in test[~test.url.isin(seen)].iterrows():
    print(f"\n[{len(done) + 1}/{len(test)}] company: {row.ticker}\n{row.title}")
    key = ""
    while key not in KEYS and key != "q":
        key = input("> ").strip().lower()
        if key == "t":
            print(str(row.text)[:600])
    if key == "q":
        break
    done.append({"url": row.url, "title": row.title, "label": KEYS[key]})
    pd.DataFrame(done).to_csv(out, index=False)
print(f"\n{len(done)}/{len(test)} saved in {out}")
