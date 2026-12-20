from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

MODEL_PATH = "./models/spiderman_sentiment"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()


def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=-1)
    prediction = torch.argmax(probs, dim=1).item()
    confidence = probs[0][prediction].item() * 100

    id2label = model.config.id2label
    label = id2label.get(prediction, id2label.get(str(prediction), "Unknown"))
    return f"{label} ({confidence:.2f}% confidence)"


print("Input: Spider-Man: Brand New Day was amazing and thrilling and full of heart.")
print("Prediction:", predict("Spider-Man: Brand New Day was amazing and thrilling and full of heart."), "\n")

print("Input: Spider-Man: Brand New Day was boring and dull and dragged too long.")
print("Prediction:", predict("Spider-Man: Brand New Day was boring and dull and dragged too long."), "\n")

print("Input: Spider-Man: Brand New Day was okay and fine and not amazing but not bad.")
print("Prediction:", predict("Spider-Man: Brand New Day was okay and fine and not amazing but not bad."), "\n")
