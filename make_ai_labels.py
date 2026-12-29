"""AI-suggested test labels (made by Claude from headlines and URLs, NOT manual and NOT blind)."""
from pathlib import Path

import pandas as pd

# Same order as data/test_labels.csv.  g=positive b=negative m=neutral s=skip
CODES = ("ggmsm" "bsmgb" "gbmss" "bsmsg" "mgbbg" "ggggm" "gmmmm" "bbmsm" "ggggs" "s")
# Uncertain cases, worth reading if you have five minutes (row numbers start at 1)
CHECK = [3, 5, 10, 12, 22, 24, 26, 32, 35, 37]
NAMES = {"g": "positive", "b": "negative", "m": "neutral", "s": "skip"}

d = pd.read_csv("data/test_labels.csv")
if len(d) != len(CODES):
    raise SystemExit(f"Expected {len(CODES)} rows, found {len(d)}. Nothing saved.")
d["label"] = [NAMES[c] for c in CODES]
Path("data/labels").mkdir(parents=True, exist_ok=True)
d[["url", "label"]].to_csv("data/labels/test_v2_ai.csv", index=False)
print(d.label.value_counts().to_string())
print("\nUncertain:")
for i in CHECK:
    print(i, d.label[i - 1], d.url[i - 1].rstrip("/").split("/")[-1])
