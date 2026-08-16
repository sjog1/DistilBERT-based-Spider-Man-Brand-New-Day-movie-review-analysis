from pathlib import Path

from datasets import load_dataset
import pandas as pd

TARGET_TOTAL = 199
LABELS = [0, 1, 2]
TRAIN_RATIO = 0.8

POSITIVE_WORDS = [
    "great", "fun", "exciting", "amazing", "thrilling", "emotional", "love", "fantastic",
    "excellent", "powerful", "vivid", "inspiring", "memorable", "brilliant", "bold",
    "captivating", "energetic", "enjoyable", "heartfelt", "immersive", "dynamic",
    "cool", "smart", "beautiful", "epic", "funny", "fresh", "full of heart",
    "heart", "loved", "amused", "delightful", "spectacular"
]

NEGATIVE_WORDS = [
    "boring", "bad", "awful", "terrible", "slow", "dragged", "dull", "weak",
    "disappointing", "horrible", "painful", "tedious", "flat", "stupid", "nonsense",
    "predictable", "confusing", "messy", "unfunny", "cringey", "overlong",
    "lazy", "forgettable", "annoying", "wasted", "broken", "poorly", "bland",
    "dragged too long"
]

NEUTRAL_WORDS = [
    "okay", "fine", "mixed", "decent", "not amazing", "not bad", "average",
    "alright", "so-so", "passable", "mid", "in-between", "acceptable",
    "uneven", "serviceable", "moderate", "safe", "standard", "fair",
    "somewhat", "decently", "okayish", "pretty average", "not great",
    "not terrible", "a little", "balanced"
]


def assign_label(text, original_label):
    text = text.lower()

    if any(phrase in text for phrase in [
        "full of heart", "thrilling", "funny", "love", "fantastic", "great",
        "amazing", "exciting", "emotional", "memorable", "excellent", "epic"
    ]):
        return 2

    if any(phrase in text for phrase in [
        "boring", "dragged too long", "awful", "terrible", "bad", "weak", "dull",
        "slow", "confusing", "predictable", "messy", "overlong", "painful"
    ]):
        return 0

    if any(phrase in text for phrase in [
        "not bad", "not amazing", "okay", "fine", "mixed", "decent", "average",
        "alright", "so-so", "passable", "mid", "fair", "balanced"
    ]):
        return 1

    return 1


def build_balanced_sample(df, target_total):
    base_count = target_total // len(LABELS)
    remainder = target_total % len(LABELS)
    label_targets = {label: base_count + (1 if idx < remainder else 0) for idx, label in enumerate(LABELS)}

    frames = []
    for label in LABELS:
        label_df = df[df['label'] == label].copy()
        if label_df.empty:
            raise ValueError(f"No matching rows found for label {label}. Need more Spider-Man reviews for that class.")

        target_per_label = label_targets[label]
        if len(label_df) >= target_per_label:
            sample = label_df.sample(n=target_per_label, random_state=42)
        else:
            repeat_count = (target_per_label // len(label_df)) + 1
            sample = pd.concat([label_df] * repeat_count, ignore_index=True).head(target_per_label)

        frames.append(sample)

    balanced = pd.concat(frames, ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced


dataset = load_dataset("stanfordnlp/imdb")
combined = pd.concat([pd.DataFrame(dataset['train']), pd.DataFrame(dataset['test'])], ignore_index=True)
combined['label'] = combined.apply(lambda row: assign_label(row['text'], row['label']), axis=1)
combined = combined[combined['text'].str.contains("spider", case=False, na=False)].copy()
combined = combined[combined['label'].isin(LABELS)].copy()

if len(combined) < TARGET_TOTAL:
    print(f"Only {len(combined)} Spider-Man-related rows found. Using all available rows instead.")
    target_total = len(combined)
else:
    target_total = TARGET_TOTAL

balanced = build_balanced_sample(combined, target_total)
train_size = int(target_total * TRAIN_RATIO)
if train_size == 0:
    train_size = 1
if train_size >= len(balanced):
    train_size = len(balanced) - 1

test_size = len(balanced) - train_size
train_df = balanced.iloc[:train_size].copy().reset_index(drop=True)
test_df = balanced.iloc[train_size:].copy().reset_index(drop=True)

Path("data").mkdir(exist_ok=True)
train_df.to_csv("data/spiderman_train.csv", index=False)
test_df.to_csv("data/spiderman_test.csv", index=False)

print(f"Saved {len(train_df)} training rows and {len(test_df)} test rows.")
print(train_df['label'].value_counts().sort_index().to_dict())
print(test_df['label'].value_counts().sort_index().to_dict())
