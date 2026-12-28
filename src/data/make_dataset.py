"""Cohen's kappa, label merge and frozen stratified 70/15/15 split."""
import sys
from itertools import combinations

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

from src.config import CLASSES, LABELS, PROC, ROOT, SEED


def main():
    if (PROC / "test.csv").exists() and "--force" not in sys.argv:
        sys.exit("Split already frozen. Use --force only before any training.")
    parts = []
    for i in (1, 2, 3):
        d = pd.read_csv(LABELS / f"member{i}.csv", sep=None, engine="python", encoding="utf-8-sig")
        d = d.dropna(subset=["label"]).copy()
        d["label"] = d.label.astype(str).str.strip().str.lower()
        d = d[d.label != "skip"]
        bad = d[~d.label.isin(CLASSES)]
        if len(bad):
            sys.exit(f"member{i}: {len(bad)} rows without a valid label, first at line {bad.index[0] + 2}")
        parts.append(d.set_index("url").label.rename(f"m{i}"))
    votes = pd.concat(parts, axis=1)
    shared = votes.dropna()
    for a, b in combinations(votes.columns, 2):
        s = votes[[a, b]].dropna()
        if len(s): print(f"kappa {a}-{b} on {len(s)}: {cohen_kappa_score(s[a], s[b]):.3f}")

    def majority(row):
        counts = row.dropna().value_counts()
        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
            return None  # three-way disagreement: dropped
        return counts.index[0]

    labels = votes.apply(majority, axis=1).dropna().rename("label").reset_index()
    labels.to_csv(ROOT / "data/annotations.csv", index=False)
    df = pd.read_csv(PROC / "corpus.csv").merge(labels, on="url")
    train, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(PROC / f"{name}.csv", index=False)
        print(name, len(part), part.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
