from pathlib import Path

from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_TOTAL = 199
LABELS = [0, 1, 2]
TRAIN_RATIO = 0.8
RANDOM_STATE = 42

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
    """Assign a three-class label, prioritizing explicit neutral/negated phrases."""
    text = text.lower()

    if any(phrase in text for phrase in (
        "not bad", "not amazing", "not great", "not terrible",
        "okay", "fine", "mixed", "decent", "average", "alright",
        "so-so", "passable", "mid", "fair", "balanced"
    )):
        return 1

    positive_matches = sum(phrase in text for phrase in POSITIVE_WORDS)
    negative_matches = sum(phrase in text for phrase in NEGATIVE_WORDS)

    if negative_matches > 0 and positive_matches > 0:
        return 2 if positive_matches > negative_matches else 0
    if positive_matches > 0:
        return 2
    if negative_matches > 0:
        return 0

    # The original IMDB score is the safest available fallback for unclassified text.
    if original_label is not None:
        return 2 if original_label == 1 else 0
    return 1


def build_balanced_sample(df, target_total):
    base_count = target_total // len(LABELS)
    remainder = target_total % len(LABELS)
    label_targets = {
        label: base_count + (1 if idx < remainder else 0)
        for idx, label in enumerate(LABELS)
    }

    frames = []
    for label in LABELS:
        label_df = df[df["label"] == label].copy()
        if label_df.empty:
            raise ValueError(
                f"No matching rows found for label {label}. "
                "The source dataset needs more Spider-Man-related reviews."
            )

        target_per_label = label_targets[label]
        if len(label_df) >= target_per_label:
            sample = label_df.sample(n=target_per_label, random_state=RANDOM_STATE)
        else:
            repeat_count = (target_per_label // len(label_df)) + 1
            sample = pd.concat([label_df] * repeat_count, ignore_index=True).head(target_per_label)

        frames.append(sample)

    balanced = pd.concat(frames, ignore_index=True)
    return balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


dataset = load_dataset("stanfordnlp/imdb")
combined = pd.concat(
    [pd.DataFrame(dataset["train"]), pd.DataFrame(dataset["test"])],
    ignore_index=True,
)
combined["label"] = combined.apply(
    lambda row: assign_label(row["text"], row["label"]), axis=1
)
combined = combined[
    combined["text"].str.contains("spider", case=False, na=False)
].copy()
combined = combined[combined["label"].isin(LABELS)].copy()

if len(combined) < TARGET_TOTAL:
    print(f"Only {len(combined)} Spider-Man-related rows found. Using all available rows instead.")
target_total = min(TARGET_TOTAL, len(combined))

balanced = build_balanced_sample(combined, target_total)
train_df, test_df = train_test_split(
    balanced,
    train_size=TRAIN_RATIO,
    random_state=RANDOM_STATE,
    stratify=balanced["label"],
)
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

Path("data").mkdir(exist_ok=True)
train_df.to_csv("data/spiderman_train.csv", index=False)
test_df.to_csv("data/spiderman_test.csv", index=False)

print(f"Saved {len(train_df)} training rows and {len(test_df)} test rows.")
print(train_df["label"].value_counts().sort_index().to_dict())
print(test_df["label"].value_counts().sort_index().to_dict())
