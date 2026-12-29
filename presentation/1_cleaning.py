"""Merge the scraped files and create the three labelling files."""
import pandas as pd

from src.config import LABELS, PROC, RAW, ROOT, SEED
from src.preprocessing.text import clean_basic, is_arabic

SHARED, EACH = 100, 300


def main():
    files = sorted(RAW.glob("*_clean.csv"))
    df = pd.concat([pd.read_csv(f).assign(source=f.stem.replace("_clean", "")) for f in files])
    df = df.dropna(subset=["title", "text"])
    df["title"], df["text"] = df.title.map(clean_basic), df.text.map(clean_basic)
    for col in ["url", "title", "text"]:
        df = df.drop_duplicates(col)
    df["lang"] = ["ar" if is_arabic(t) else "fr" for t in df.text]
    df = df.reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROC / "corpus.csv", index=False)
    (ROOT / "data/sample").mkdir(parents=True, exist_ok=True)
    df[["url", "title", "date", "ticker", "lang", "source"]].head(20).to_csv(
        ROOT / "data/sample/sample.csv", index=False)
    print(len(df), "articles\n", df.source.value_counts(), "\n", df.lang.value_counts())

    LABELS.mkdir(parents=True, exist_ok=True)
    if list(LABELS.glob("member*.csv")):
        print("Labelling files already exist; not overwritten.")
        return
    pool = df.sample(frac=1, random_state=SEED)
    shared, rest = pool.iloc[:SHARED], pool.iloc[SHARED:]
    for i in range(3):
        part = pd.concat([shared, rest.iloc[i * EACH:(i + 1) * EACH]])
        part = part[["url", "ticker", "title", "text"]].assign(label="")
        part.to_csv(LABELS / f"member{i + 1}.csv", index=False, encoding="utf-8-sig")
        print(f"member{i + 1}.csv: {len(part)} rows")


if __name__ == "__main__":
    main()
