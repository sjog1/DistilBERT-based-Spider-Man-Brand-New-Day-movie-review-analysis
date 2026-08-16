from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("./models/spiderman_sentiment")
model = AutoModelForSequenceClassification.from_pretrained("./models/spiderman_sentiment")

def predict(text):
    # Encode input
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)

    # Get probabilities with softmax
    probs = F.softmax(outputs.logits, dim=-1)

    # Predicted class index
    prediction = torch.argmax(probs, dim=1).item()

    # Confidence score for that class
    confidence = probs[0][prediction].item() * 100

    # Map index to label
    label = ["Negative", "Neutral", "Positive"][prediction]

    return f"{label} ({confidence:.2f}% confidence)"

# Test inputs
print("Input: Spider-Man: Brand New Day was amazing and thrilling and full of heart.")
print("Prediction:", predict("Spider-Man: Brand New Day was amazing and thrilling and full of heart."), "\n")

print("Input: Spider-Man: Brand New Day was boring and dull and dragged too long.")
print("Prediction:", predict("Spider-Man: Brand New Day was boring and dull and dragged too long."), "\n")

print("Input: Spider-Man: Brand New Day was okay and fine and not amazing but not bad.")
print("Prediction:", predict("Spider-Man: Brand New Day was okay and fine and not amazing but not bad."), "\n")
