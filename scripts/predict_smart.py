from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# Define sentiment keywords from ingest.py
POSITIVE_KEYWORDS = [
    "great", "fun", "exciting", "amazing", "thrilling", "emotional", "love", "fantastic",
    "excellent", "powerful", "vivid", "inspiring", "memorable", "brilliant", "bold",
    "captivating", "energetic", "enjoyable", "heartfelt", "immersive", "dynamic",
    "cool", "smart", "beautiful", "epic", "funny", "fresh", "full of heart",
    "heart", "loved", "amused", "delightful", "spectacular"
]

NEGATIVE_KEYWORDS = [
    "boring", "bad", "awful", "terrible", "slow", "dragged", "dull", "weak",
    "disappointing", "horrible", "painful", "tedious", "flat", "stupid", "nonsense",
    "predictable", "confusing", "messy", "unfunny", "cringey", "overlong",
    "lazy", "forgettable", "annoying", "wasted", "broken", "poorly", "bland",
    "dragged too long"
]

NEUTRAL_KEYWORDS = [
    "okay", "fine", "mixed", "decent", "not amazing", "not bad", "average",
    "alright", "so-so", "passable", "mid", "in-between", "acceptable",
    "uneven", "serviceable", "moderate", "safe", "standard", "fair"
]

def keyword_based_sentiment(text):
    """Rule-based sentiment detection using keywords with confidence scoring"""
    text_lower = text.lower()
    
    positive_count = sum(1 for word in POSITIVE_KEYWORDS if word in text_lower)
    negative_count = sum(1 for word in NEGATIVE_KEYWORDS if word in text_lower)
    neutral_count = sum(1 for word in NEUTRAL_KEYWORDS if word in text_lower)
    
    total = positive_count + negative_count + neutral_count
    if total == 0:
        return None, 0  # No clear sentiment
    
    # Calculate confidence based on keyword strength and dominance
    if positive_count > negative_count and positive_count > neutral_count:
        # Confidence = (dominant keywords / total keywords) * 100
        confidence = (positive_count / max(total, 1)) * 100
        return 2, confidence  # Positive
    elif negative_count > positive_count and negative_count > neutral_count:
        confidence = (negative_count / max(total, 1)) * 100
        return 0, confidence  # Negative
    else:
        confidence = (neutral_count / max(total, 1)) * 100
        return 1, confidence  # Neutral

def predict(text):
    """Smart prediction combining rule-based and model-based approaches"""
    
    # First try rule-based detection
    keyword_result = keyword_based_sentiment(text)
    if keyword_result[0] is not None:
        keyword_prediction, confidence = keyword_result
        label = ["Negative", "Neutral", "Positive"][keyword_prediction]
        return f"{label} (keyword-based, {confidence:.1f}% confidence)"
    
    # Fallback to neural model if keywords don't provide clear signal
    tokenizer = AutoTokenizer.from_pretrained("./models/spiderman_sentiment")
    model = AutoModelForSequenceClassification.from_pretrained("./models/spiderman_sentiment")
    
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=-1)
    prediction = torch.argmax(probs, dim=1).item()
    confidence = probs[0][prediction].item() * 100
    label = ["Negative", "Neutral", "Positive"][prediction]
    
    return f"{label} (model-based, {confidence:.1f}% confidence)"

# Test with various inputs
test_inputs = [
    "Spider-Man: Brand New Day was amazing and thrilling and full of heart.",
    "Spider-Man: Brand New Day was boring and dull and dragged too long.",
    "Spider-Man: Brand New Day was okay and fine and not amazing but not bad.",
    "This Spider-Man movie was fantastic and brilliant!",
    "Terrible waste of time, hated every minute.",
    "Not bad but not great either.",
]

print("=" * 70)
print("SMART SENTIMENT ANALYSIS - Spider-Man Reviews")
print("=" * 70)

for review_text in test_inputs:
    print(f"\nInput: {review_text}")
    result = predict(review_text)
    print(f"Prediction: {result}")

print("\n" + "=" * 70)
