"""Figures and statistics for the report, from the current data. Trains no classifier.

Usage: python eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLASSES, PROC, REPORTS
from src.preprocessing.text import preprocess_classic

OUT = REPORTS / "eda"


def save(name, title, xlabel="", ylabel="articles"):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=150)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_csv(PROC / "corpus.csv")
    splits = {s: pd.read_csv(PROC / f"{s}.csv") for s in ("train", "val", "test")}

    sources = corpus.source.value_counts()
    sources.plot.bar(rot=0)
    save("sources", "Articles by source")

    classes = pd.DataFrame({s: d.label.value_counts() for s, d in splits.items()}
                           ).reindex(CLASSES).fillna(0).astype(int)
    classes.plot.bar(rot=0)
    save("classes", "Classes per split (test: original labels)")

    words = corpus.text.str.split().str.len()
    words.clip(upper=1500).plot.hist(bins=40)
    save("lengths", "Article length (values above 1500 grouped)", "words")

    train = splits["train"]
    docs = [preprocess_classic(t) for t in train.title + ". " + train.text]
    # Same settings as src/models/baseline.py
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = word.fit_transform(docs)
    char.fit(docs)

    terms = word.get_feature_names_out()
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, label in zip(axes, CLASSES):
        mean = X[(train.label == label).to_numpy()].mean(axis=0).A1
        pd.Series(mean, index=terms).nlargest(15)[::-1].plot.barh(ax=ax, title=label)
    fig.suptitle("Top terms by mean TF-IDF (training set)")
    fig.tight_layout()
    fig.savefig(OUT / "top_terms.png", dpi=150)
    plt.close(fig)

    stats = "\n".join([
        f"Articles in corpus: {len(corpus)}",
        sources.to_string(),
        "\nClasses per split:",
        classes.to_string(),
        f"\nWords per article: median {words.median():.0f}, mean {words.mean():.0f}, "
        f"min {words.min()}, max {words.max()}",
        f"Word features (1-2 grams, min_df=2, train): {len(terms)}",
        f"Character features (3-5 grams, char_wb, min_df=2, train): {len(char.vocabulary_)}",
    ])
    (OUT / "stats.txt").write_text(stats)
    print(stats)


if __name__ == "__main__":
    main()
