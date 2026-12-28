import pandas as pd

from src.config import PROC


def load(split):
    d = pd.read_csv(PROC / f"{split}.csv")
    return (d.title + ". " + d.text).tolist(), d.label.tolist()
