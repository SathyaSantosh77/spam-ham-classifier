# 📌 Spam Classifier (BERT Fine-Tuned)

[![Model](https://img.shields.io/badge/Model-Hugging%20Face-blue)](https://huggingface.co/Sathya77/spam-ham-classifier)

## Introduction
It is a spam vs ham (not spam) classifier built using a BERT model fine-tuned on SMS spam data.
The goal is to help detect unwanted spam messages while keeping normal communications intact.
I created and uploaded this model as part of my learning journey into NLP and Transformers.  
The model was trained on a spam/ham dataset with high accuracy and strong F1 performance.  
It can be used for SMS filtering, email pre-screening, or any application requiring spam detection.
## 📖 Model Details
- **Architecture**: BERT base (bert-base-cased)
- **Task**: Binary Text Classification
- **Labels**: `0 = ham`, `1 = spam`
- **Dataset**: Custom spam/ham dataset (e.g., SMS Spam Collection)
- **Fine-tuned epochs**: 3
- **Framework**: Hugging Face Transformers
## 📊 Data

`SMS_Spam.csv` has **5,574 messages**: 4,827 ham (86.6%) and 747 spam (13.4%). Because the classes are imbalanced,
accuracy alone would look good even for a weak model, so F1, precision and recall are reported too.

The CSV contains 414 repeated messages. `train.py` removes them before splitting (5,160 messages remain): in a plain
80/20 split of the raw data, 139 of the 1,114 test messages are also in the training set.

## 🧪 Evaluation Results

Held-out test set: 1,032 unique messages, none of them seen in training (`train.py`, seed 42):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **BERT, trained with `train.py`** | **99.4%** | **98.4%** | **96.9%** | **97.6%** |
| TF-IDF + logistic regression (`baseline.py`) | 98.8% | 94.6% | 96.1% | 95.3% |

Most of the score comes from the task being easy; BERT's gain over the simple baseline is mainly in precision (fewer
normal messages marked as spam).

The published model on the Hub comes from the notebook. Its scores there (accuracy 99.3%, precision 100%, recall
95.1%, F1 97.5%) are on the 892 **validation** messages, from a split that still contained the repeats.

## 🚀 How to Use
```python
from transformers import pipeline

classifier = pipeline("text-classification", model="Sathya77/spam-ham-classifier")

classifier("Congratulations! You won a free gift card!")
# → [{'label': 'LABEL_1', 'score': 0.99}]   (LABEL_0 = ham, LABEL_1 = spam)
```
## 🚀 Limitations and Future Work
- May not generalize perfectly to domains outside SMS/email.  
- Some borderline spam messages may still be misclassified.  
- Future improvements: larger training data, multilingual support.

## Reproduce the training

```bash
pip install -r requirements.txt
python train.py --output spam-ham-classifier
python train.py --max-steps 20                        # quick smoke test
python evaluate_model.py spam-ham-classifier          # held-out scores and every misclassified message
python predict.py --model spam-ham-classifier "..."   # use your own model
python baseline.py                                    # the TF-IDF comparison
```

`train.py` uses the same recipe as the notebook, but without repeated messages and with a fixed seed and a stratified
80/20 split, so the test numbers can be reproduced (about 2 minutes on an 8 GB GPU). The notebook's split was random, so its exact numbers can differ slightly.

## Repository

| File | What it is |
|---|---|
| `spam-ham-classification.ipynb` | Data loading, tokenisation, fine-tuning bert-base-cased for 3 epochs, evaluation |
| `train.py` | Reproducible training script (seeded, stratified split) |
| `evaluate_model.py` | Held-out scores and the misclassified messages of a trained model |
| `baseline.py` | TF-IDF + logistic regression on the same split |
| `predict.py` | Command-line script: `python predict.py "your message"` |
| `SMS_Spam.csv` | The SMS Spam Collection data used for training and testing |

The fine-tuned weights (433 MB) are on [Hugging Face](https://huggingface.co/Sathya77/spam-ham-classifier).

## Data

SMS Spam Collection (Almeida & Hidalgo, UCI Machine Learning Repository).
