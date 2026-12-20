# Project Flow: Spider-Man Review Sentiment Analysis

## Technical Overview

1. **Dataset ingestion:** `scripts/ingest.py` downloads the StanfordNLP IMDB dataset using the Hugging Face `datasets` library. The source contains 50,000 movie reviews split into training and test sets.

2. **Review filtering:** The script combines the source splits and filters reviews containing the word “spider” so that only Spider-Man-related text is retained.

3. **Keyword-based labeling:** Each filtered review is assigned a three-class label: `0` for Negative, `1` for Neutral, or `2` for Positive. Neutral negation phrases such as “not bad” or “not great” are checked before positive and negative keyword lists.

4. **Balanced sampling:** `build_balanced_sample()` creates a target of 199 rows when enough source records exist. It allocates approximately equal quantities to negative, neutral, and positive labels. The data is shuffled with a fixed random state for reproducibility.

5. **Stratified train/test split:** `train_test_split()` divides the balanced dataset into 80% training data and 20% test data. `stratify=balanced["label"]` ensures that all three classes remain represented in both splits.

6. **Tokenization:** `scripts/preprocess.py` loads the CSV files and tokenizes the text with the `distilbert-base-uncased` tokenizer. Each review is truncated to 256 tokens and padded to create fixed-length model inputs.

7. **Model fine-tuning:** `scripts/train.py` loads DistilBERT or continues from `models/spiderman_sentiment`. The final classification layer is configured for three labels, and Hugging Face `Trainer` fine-tunes the model using the training and test datasets.

8. **Training configuration:** The model trains for three epochs with a learning rate of `3e-5`, batch size `8`, weight decay `0.01`, and warmup of five steps. The loss-producing configuration and epoch-level checkpoints are used to retain the best model.

9. **Prediction pipeline:** `scripts/predict.py` tokenizes a new review, performs a forward pass through DistilBERT, applies softmax to logits, and selects the class with the highest probability. It then maps the class index to Negative, Neutral, or Positive with confidence.

10. **Smart prediction example:** `scripts/predict_smart.py` first detects clear keyword or negation patterns and then falls back to the neural model. For example, “The movie was amazing and thrilling” returns Positive, “The movie was boring and dull” returns Negative, and “The movie was okay but not amazing” returns Neutral.

11. **End-to-end architecture flow:** `IMDB reviews → Spider-Man filtering → keyword labeling → balanced stratified split → DistilBERT tokenization`  
    `→ 3-class fine-tuning → softmax prediction → Negative / Neutral / Positive result with confidence`
