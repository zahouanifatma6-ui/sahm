"""Score saved test predictions against the original and the re-checked labels.

Usage:
  python score_test.py NAME            one annotator
  python score_test.py NAME1 NAME2     two annotators (kappa + disagreements)
No model is trained or run.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             cohen_kappa_score, f1_score)

from src.config import CLASSES, LABELS, PROC, REPORTS, ROOT

# Same rules as src/data/weak_dataset.py
RULES = {
    "positive": r"hausse|progress|bénéfice|croissance|amélior|record|augment|rebond|bondi",
    "negative": r"baisse|recul|chute|perte|déficit|suspen|pénalis|dévisse|repli|dégringol|diminu|bloqu",
    "neutral": r"assemblée|nomination|nomme|\blance|partenariat|signe|inaugur|communiqu|convention",
}
MODELS = ["xlmr_weighted", "xlmr_unweighted", "baseline_logreg", "baseline_svm"]


def annotator(name):
    return pd.read_csv(LABELS / f"test_v2_{name}.csv").set_index("url").label


def new_labels(names, urls):
    votes = pd.concat([annotator(n).rename(n) for n in names], axis=1).reindex(urls)
    if votes.isna().any().any():
        sys.exit("Labelling is not finished for every test article.")
    if len(names) == 1:
        return votes[names[0]]
    a, b = names
    print(f"Agreement: {(votes[a] == votes[b]).mean():.1%}, "
          f"Cohen's kappa: {cohen_kappa_score(votes[a], votes[b]):.3f} (n={len(votes)})")
    path = LABELS / "test_v2_disagreements.csv"
    diff = votes[votes[a] != votes[b]]
    final = votes[a].copy()
    if len(diff):
        old = pd.read_csv(path).set_index("url") if path.exists() else None
        stale = old is None or not diff.index.isin(old.index).all()
        if stale or old.final.isna().any():
            if stale:
                diff.assign(final="").to_csv(path)
            sys.exit(f"{len(diff)} disagreements. Discuss them, fill 'final' in {path}, rerun.")
        final.loc[diff.index] = old.loc[diff.index, "final"].str.strip().str.lower()
    return final


def main():
    names = sys.argv[1:]
    if len(names) not in (1, 2):
        sys.exit(__doc__)
    test = pd.read_csv(PROC / "test.csv")
    text = test.title + ". " + test.text
    old = test.label
    new = pd.Series(new_labels(names, test.url).values, index=test.index)
    bad = set(new) - set(CLASSES) - {"skip"}
    if bad:
        sys.exit(f"Invalid labels: {bad}")

    preds = {}
    for m in MODELS:
        path = REPORTS / f"errors_{m}.csv"
        if not path.exists():
            print(f"MISSING {path.name}: unzip reports.zip from Colab. Model not scored.")
            continue
        err = pd.read_csv(path, encoding="utf-8-sig")
        wrong = dict(zip(err.text, err.predicted))
        matched = text.isin(wrong).sum()
        if matched != len(err):
            sys.exit(f"{path.name}: matched {matched} of {len(err)} rows. test.csv has changed.")
        # A test article absent from the error file was predicted as its original label
        preds[m] = pd.Series([wrong.get(t, y) for t, y in zip(text, old)], index=test.index)

    preds["majority (always positive)"] = pd.Series("positive", index=test.index)
    hits = pd.DataFrame({c: test.title.str.contains(p, case=False) for c, p in RULES.items()})
    preds["keyword rules"] = hits.idxmax(axis=1).where(hits.sum(axis=1) == 1, "positive")

    out = REPORTS / "v2"
    out.mkdir(parents=True, exist_ok=True)
    keep = new != "skip"
    rows, reports = [], []
    for name, pred in preds.items():
        for version, gold, mask in (("original", old, old.notna()), ("rechecked", new, keep)):
            y, p = gold[mask], pred[mask]
            rows.append({"model": name, "labels": version, "n": len(y),
                         "accuracy": accuracy_score(y, p),
                         "macro_f1": f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
                         "weighted_f1": f1_score(y, p, labels=CLASSES, average="weighted", zero_division=0)})
            reports.append(f"== {name} / {version} labels ==\n" + classification_report(
                y, p, labels=CLASSES, zero_division=0, digits=3))
        ConfusionMatrixDisplay.from_predictions(new[keep], pred[keep], labels=CLASSES)
        plt.title(f"{name} (rechecked labels)")
        plt.savefig(out / f"confusion_{name.split()[0]}.png", dpi=150, bbox_inches="tight")
        plt.close()

    table = pd.DataFrame(rows)
    table.to_csv(out / "results_test_v2.csv", index=False)
    (out / "classification_reports.txt").write_text("\n".join(reports))
    pd.DataFrame({"url": test.url, "label": new}).to_csv(ROOT / "data/test_labels_v2.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nLabels changed: {(old != new).sum()} of {len(test)} (skipped: {(~keep).sum()})")


if __name__ == "__main__":
    main()
