"""Fine-tune bert-base-cased on SMS_Spam.csv, reproducibly.

Same recipe as the notebook (learning rate 1e-5, cosine schedule, 3 epochs, evaluation every epoch), but with a
fixed seed and a stratified split, so the numbers can be reproduced.

Usage:
    python train.py --output spam-ham-classifier [--epochs 3] [--max-steps 20]
"""
import argparse

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from spam_classifier.data import LABELS, drop_duplicates, load_messages, stratified_split
from spam_classifier.metrics import compute_metrics

BASE = "bert-base-cased"


def to_dataset(rows, tokenizer):
    ds = Dataset.from_dict({"text": [t for t, _ in rows], "labels": [y for _, y in rows]})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True), batched=True, remove_columns=["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="SMS_Spam.csv")
    parser.add_argument("--output", default="spam-ham-classifier")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (for a quick smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows, test_rows = stratified_split(drop_duplicates(load_messages(args.data)), test_size=0.2, seed=args.seed)
    train_rows, val_rows = stratified_split(train_rows, test_size=0.2, seed=args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2, id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)})
    trainer = Trainer(
        model=model,
        args=TrainingArguments(args.output, eval_strategy="epoch", learning_rate=1e-5, lr_scheduler_type="cosine",
                               num_train_epochs=args.epochs, max_steps=args.max_steps, seed=args.seed,
                               fp16=torch.cuda.is_available(), report_to=[]),
        train_dataset=to_dataset(train_rows, tokenizer),
        eval_dataset=to_dataset(val_rows, tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print("test:", trainer.evaluate(to_dataset(test_rows, tokenizer), metric_key_prefix="test"))
    trainer.save_model(args.output)


if __name__ == "__main__":
    main()
