"""Fine-tune XLM-RoBERTa. Run on a GPU (Google Colab)."""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from src.config import CLASSES, MODELS, REPORTS, SEED
from src.data_io import load
from src.evaluation.metrics import scores
from src.preprocessing.text import clean_basic

NAME = "xlm-roberta-base"


class Articles(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok([clean_basic(t) for t in texts], truncation=True, max_length=256)
        self.y = [CLASSES.index(l) for l in labels]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.y[i]}


class WeightedTrainer(Trainer):
    def __init__(self, *args, weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = None if self.weights is None else self.weights.to(out.logits.device)
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-class-weights", action="store_true")
    weighted = not ap.parse_args().no_class_weights
    set_seed(SEED)
    tag = "xlmr_weighted" if weighted else "xlmr_unweighted"
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAME, num_labels=3, id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)})
    (X, y), (Xv, yv) = load("train"), load("val")
    train, val = Articles(X, y, tok), Articles(Xv, yv, tok)
    weights = None
    if weighted:
        w = compute_class_weight("balanced", classes=np.arange(3), y=np.array(train.y))
        weights = torch.tensor(w, dtype=torch.float)
    args = TrainingArguments(
        output_dir=f"/tmp/{tag}", num_train_epochs=3, learning_rate=2e-5,
        per_device_train_batch_size=16, per_device_eval_batch_size=32, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="no", seed=SEED, report_to="none")
    trainer = WeightedTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                              data_collator=DataCollatorWithPadding(tok), weights=weights)
    trainer.train()
    pred = trainer.predict(val).predictions.argmax(1)
    result = {"model": tag, **scores(yv, [CLASSES[i] for i in pred])}
    print(result)
    model.save_pretrained(MODELS / tag)
    tok.save_pretrained(MODELS / tag)
    REPORTS.mkdir(exist_ok=True)
    pd.DataFrame([result]).to_csv(REPORTS / f"results_val_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
