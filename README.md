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

## 🧪 Evaluation Results
| Metric      | Score  |
|-------------|--------|
| Accuracy    | 99.3%  |
| F1 Score    | 97.5%  |
| Precision   | 100%   |
| Recall      | 95.1%  |
## 🚀 How to Use
```python
from transformers import pipeline

classifier = pipeline("text-classification", model="Sathya77/spam-ham-classifier")

classifier("Congratulations! You won a free gift card!")
# → [{'label': 'spam', 'score': 0.99}]
```
## 🚀 Limitations and Future Work
- May not generalize perfectly to domains outside SMS/email.  
- Some borderline spam messages may still be misclassified.  
- Future improvements: larger training data, multilingual support.

## Reproduce the training

```bash
pip install -r requirements.txt
python train.py --output spam-ham-classifier          # about 10 minutes on a laptop GPU
python train.py --max-steps 20                        # quick smoke test
```

`train.py` uses the same recipe as the notebook, but with a fixed seed and a stratified 80/20 split, so the test
numbers can be reproduced. The notebook's split was random, so its exact numbers can differ slightly.

## Repository

| File | What it is |
|---|---|
| `spam-ham-classification.ipynb` | Data loading, tokenisation, fine-tuning bert-base-cased for 3 epochs, evaluation |
| `train.py` | Reproducible training script (seeded, stratified split) |
| `predict.py` | Command-line script: `python predict.py "your message"` |
| `SMS_Spam.csv` | The SMS Spam Collection data used for training and testing |

The fine-tuned weights (433 MB) are on [Hugging Face](https://huggingface.co/Sathya77/spam-ham-classifier).

## Data

SMS Spam Collection (Almeida & Hidalgo, UCI Machine Learning Repository).
