import os

from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

LABEL_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}
MODEL_NAME = "distilbert-base-uncased"
MODEL_PATH = "./models/spiderman_sentiment"

dataset = load_from_disk("data/tokenized")

if os.path.exists(MODEL_PATH):
    print(f"Loading existing model from {MODEL_PATH}")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
else:
    print("Loading base model from Hugging Face...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

model.config.id2label = ID_TO_LABEL
model.config.label2id = LABEL_TO_ID

training_args = TrainingArguments(
    output_dir="./models",
    eval_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=5,
    logging_steps=5,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

print("Starting training...")
trainer.train()
print("Saving trained model...")
model.save_pretrained(MODEL_PATH)
print("Training complete!")
