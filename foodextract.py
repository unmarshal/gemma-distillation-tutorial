"""Shared FoodExtract split and two-line reply contract."""

import ast
import json
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).parent / "datasets"
DATASET_REVISION = "444b184ce8ae14735f2b8043359f87ddb4b8e3ef"
CATEGORIES = ("food_items", "drink_items")

INSTRUCTIONS = """Read the caption and list only the foods and beverages actually present.
Use the specific item names from the caption, in order, once each. Keep the name's
flavor or variety. Omit quantities, serving vessels and incidental visual details.
Treat a prepared dish as one item. Include separate sides and drinks.
Exclude imagined, depicted, written, absent or merely requested items.
An empty container, furniture, or a flavor name alone does not establish a beverage.
Return exactly two lines with Python lists of strings. Use [] for an empty list.
food_items: [...]
drink_items: [...]"""


def extraction_prompt(caption):
    return [{"role": "user", "content": f"{INSTRUCTIONS}\n\nCaption: {caption}"}]


def extraction_target(food_items, drink_items):
    return f"food_items: {food_items}\ndrink_items: {drink_items}"


def load_splits():
    data = load_dataset("mrdbourke/FoodExtract-1k", revision=DATASET_REVISION, split="train")
    return data.train_test_split(test_size=0.1, seed=1)


def item_key(text):
    return " ".join(text.casefold().split())


def normalized_items(items):
    return {item_key(item) for item in items}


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


def json_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def checked_rows(rows, held_out):
    seen = set()
    for row in rows:
        caption = row["sequence"]
        key = item_key(caption)
        if not key or key in held_out or key in seen:
            raise ValueError(f"Blank, duplicate, or held-out caption: {caption!r}")
        seen.add(key)
        yield row


def held_out_captions(validation):
    held_out = {item_key(row["sequence"]) for row in validation}
    for filename in ("foodextract-eval-128.jsonl", "drinks-check.jsonl"):
        held_out.update(item_key(row["sequence"]) for row in json_rows(DATA_DIR / filename))
    return held_out


def reviewed_rows(path, validation):
    accepted = []
    for row in checked_rows(json_rows(path), held_out_captions(validation)):
        if row["review"] == "reject":
            continue
        if row["review"] != "accept":
            raise ValueError(f"Finish reviewing {path} before training")
        if parse_items(row["reply"]) is None:
            raise ValueError(f"Malformed accepted reply for {row['sequence']!r}")
        accepted.append(row)
    if not accepted:
        raise ValueError(f"No accepted teacher answers in {path}")
    return accepted
