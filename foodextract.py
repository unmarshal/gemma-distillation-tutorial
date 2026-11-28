"""Shared FoodExtract split and two-line reply contract."""

import ast
import random

from datasets import load_dataset

DATASET_REVISION = "444b184ce8ae14735f2b8043359f87ddb4b8e3ef"
CATEGORIES = ("food_items", "drink_items")


def load_splits():
    data = load_dataset("mrdbourke/FoodExtract-1k", revision=DATASET_REVISION, split="train")
    return data.train_test_split(test_size=0.1, seed=1)


def item_key(text):
    return " ".join(text.casefold().split())


def normalized_items(items):
    return {item_key(item) for item in items}


def paired_training_captions(train):
    """Compose two labeled training photos and preserve their item order."""
    rng = random.Random(42)
    rows = [(row["sequence"], ast.literal_eval(row["gpt-oss-120b-label"])) for row in train]
    drinks = [row for row in rows if row[1]["drink_items"]]
    food_only = [
        row
        for row in rows
        if row[1]["food_items"] and not row[1]["drink_items"] and len(row[0]) < 400
    ]
    without_drinks = [row for row in rows if not row[1]["drink_items"]]
    # Include paired negatives so the two-photo wording cannot itself imply a drink.
    anchors = drinks * 2 + rng.sample(without_drinks, len(drinks))
    for anchor in anchors:
        companion = rng.choice(food_only)
        if anchor == companion:
            continue
        first, second = rng.sample([anchor, companion], k=2)
        labels = {}
        for category in CATEGORIES:
            unique = {}
            for name in first[1][category] + second[1][category]:
                unique.setdefault(item_key(name), name)
            labels[category] = list(unique.values())
        yield {"sequence": f"First photo: {first[0]}\n\nSecond photo: {second[0]}", **labels}


def parse_items(text):
    """Parse the two-line extraction contract. None denotes a malformed reply."""
    lines = text.strip().splitlines()
    if len(lines) != len(CATEGORIES):
        return None
    result = {}
    for key, line in zip(CATEGORIES, lines):
        name, _, value = line.partition(":")
        value = value.strip()
        if name.strip() != key or not (value.startswith("[") and value.endswith("]")):
            return None
        try:
            items = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return None
        if not isinstance(items, list) or not all(
            isinstance(item, str) and item.strip() for item in items
        ):
            return None
        result[key] = normalized_items(items)
    return result
