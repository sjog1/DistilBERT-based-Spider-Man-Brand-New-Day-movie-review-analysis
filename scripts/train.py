from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
import os

dataset = load_from_disk("data/tokenized")

# Try to load existing model, fallback to pretrained
model_path = "./models/spiderman_sentiment"
if os.path.exists(model_path):
    print(f"Loading existing model from {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
else:
    print("Loading base model from Hugging Face...")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)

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
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
)

print("Starting training...")
trainer.train()
print("Saving trained model...")
model.save_pretrained("./models/spiderman_sentiment")
print("Training complete!")
