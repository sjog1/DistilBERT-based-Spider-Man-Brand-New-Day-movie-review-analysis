# Spider-Man Review Sentiment Analysis

A DistilBERT three-class sentiment classifier for Spider-Man movie reviews.

## Labels

- `0`: Negative
- `1`: Neutral
- `2`: Positive

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Pipeline

```powershell
python scripts/ingest.py
python scripts/preprocess.py
python scripts/train.py
python scripts/predict.py
python scripts/predict_smart.py
```

`ingest.py` downloads the StanfordNLP IMDB dataset, filters Spider-Man-related reviews, creates balanced keyword labels, and performs a stratified 80/20 split.

`preprocess.py` tokenizes text with `distilbert-base-uncased` and saves the Hugging Face dataset to `data/tokenized`.

`train.py` fine-tunes DistilBERT or continues training the saved classifier in `models/spiderman_sentiment`.

## Prediction Scripts

- `predict.py` runs model-only inference on three example reviews.
- `predict_smart.py` checks clear keyword and negation patterns first, then falls back to the neural model.

## Generated Files

- `data/spiderman_train.csv`
- `data/spiderman_test.csv`
- `data/tokenized/`
- `models/spiderman_sentiment/`

The data, virtual environment, and model outputs are generated artifacts and should not be committed to source control.
