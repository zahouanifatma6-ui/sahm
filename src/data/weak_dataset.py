"""Train/val: keyword-rule labels (automatic). Test: hand labels only."""
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import CLASSES, LABELS, PROC, SEED

RULES = {
    "positive": r"hausse|progress|bénéfice|croissance|amélior|record|augment|rebond|bondi",
    "negative": r"baisse|recul|chute|perte|déficit|suspen|pénalis|dévisse|repli|dégringol|diminu|bloqu",
    "neutral": r"assemblée|nomination|nomme|\blance|partenariat|signe|inaugur|communiqu|convention",
}

df = pd.read_csv(PROC / "corpus.csv")
gold = pd.read_csv(LABELS / "backup_member1.csv", sep=None, engine="python", encoding="utf-8-sig")
gold = gold[gold.label.isin(CLASSES)]
test = df.merge(gold[["url", "label"]], on="url")

pool = df[df.ticker.notna() & ~df.url.isin(gold.url)
          & ~df.title.str.contains("tunindex|indice|marché boursier|bourse de tunis", case=False)]
hits = pd.DataFrame({c: pool.title.str.contains(p, case=False) for c, p in RULES.items()})
clear = hits.sum(axis=1) == 1  # keep headlines matching exactly one class
pool = pool[clear].assign(label=hits[clear].idxmax(axis=1))

train, val = train_test_split(pool, test_size=0.15, stratify=pool.label, random_state=SEED)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(PROC / f"{name}.csv", index=False)
    print(name, len(part), part.label.value_counts().to_dict())
