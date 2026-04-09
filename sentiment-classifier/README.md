# Sentiment Classifier — BERT Fine-tuning on IMDb

Fine-tuned DistilBERT on the IMDb dataset for binary sentiment
classification using HuggingFace Transformers and PyTorch.
Trained on 5,000 examples, evaluated on 1,000 held-out reviews.

## Results

| Metric          | Score |
| --------------- | ----- |
| Accuracy        | 88.1% |
| Training Loss   | 0.305 |
| Validation Loss | 0.352 |

## Sample predictions

| Input                                                        | Prediction | Confidence |
| ------------------------------------------------------------ | ---------- | ---------- |
| "This movie was absolutely brilliant, I loved every second." | Positive   | 99%        |
| "Terrible film. Waste of two hours. Would not recommend."    | Negative   | 99%        |
| "It was okay, nothing special but not unwatchable either."   | Positive   | 52%        |

## Quick start

pip install -r requirements.txt
python train.py

## What I learned

- How transformer tokenization and attention masks work
- How to fine-tune a pretrained model on a downstream classification task
- How training loss and validation loss behave across epochs
- How to build an inference pipeline with HuggingFace

## Tech stack

Python · HuggingFace Transformers · DistilBERT · PyTorch · scikit-learn · Google Colab
