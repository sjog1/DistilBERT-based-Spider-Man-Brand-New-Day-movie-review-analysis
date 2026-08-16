from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

dataset = load_dataset("csv", data_files={"train": "data/spiderman_train.csv",
                                          "test": "data/spiderman_test.csv"})

def tokenize(batch):
    return tokenizer(batch['text'], padding="max_length", truncation=True)

tokenized = dataset.map(tokenize, batched=True)
tokenized.save_to_disk("data/tokenized")
