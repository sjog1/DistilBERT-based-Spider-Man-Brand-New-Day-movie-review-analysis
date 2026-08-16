This project analyzes sentiment in Spider-Man movie reviews using a fine-tuned DistilBERT model. It classifies reviews into three sentiment categories: Negative (0), Neutral (1), and Positive (2).

Key Components

Scripts
ingest.py - Loads IMDB dataset, filters for Spider-Man reviews, assigns labels using keyword matching, and creates balanced train/test CSV files
train.py - Fine-tunes the DistilBERT model on the Spider-Man review dataset
preprocess.py - Tokenizes and preprocesses data for model training
predict.py - Makes sentiment predictions on new review text
predict_smart.py - Enhanced prediction script with additional features

Data
spiderman_train.csv - Balanced training dataset (~160 reviews)
spiderman_test.csv - Test dataset (~40 reviews)
Tokenized datasets in Arrow format for efficient training

Model
Pre-trained DistilBERT fine-tuned on Spider-Man reviews
Outputs: Negative, Neutral, or Positive with confidence scores
Checkpoints saved at various training stages

Quick Start
python scripts/ingest.py      # Generate datasets
python scripts/train.py       # Train the model
python scripts/predict.py     # Make predictions

Sentiment Labels
Positive (2): full of heart, thrilling, amazing, excellent, etc.
Negative (0): boring, awful, weak, dull, etc.
Neutral (1): okay, fine, mixed, average, etc.
