"""Extract literal beverage mentions with a BIO token classifier."""

import re

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from foodextract import item_key


def encode_caption(tokenizer, text):
    return tokenizer(
        text,
        max_length=512,
        truncation=True,
        stride=64,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )


def drink_offsets(text, items):
    spans = []
    for item in sorted(set(items), key=len, reverse=True):
        words = item.split()
        if not words:
            continue
        pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)"
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            a, b = match.span()
            if all(b <= x or a >= y for x, y in spans):
                spans.append((a, b))
    return sorted(spans)


def token_labels(offsets, mentions):
    labels = [0 if a < b else -100 for a, b in offsets]
    for a, b in mentions:
        positions = [i for i, (x, y) in enumerate(offsets) if x < y and y > a and x < b]
        if positions:
            first, *rest = positions
            labels[first] = 1
            for i in rest:
                labels[i] = 2
    return labels


class DrinkExtractor:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path):
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True)
        if not hasattr(model.config, "drink_threshold"):
            raise ValueError(f"No calibrated drink threshold in {path}")
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        return cls(model, tokenizer)

    @torch.inference_mode()
    def candidates(self, text):
        """Return source spans and the mean token confidence for each mention."""
        encoded = encode_caption(self.tokenizer, text)
        found = {}
        for ids, offsets in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
            inputs = torch.tensor([ids], device=self.model.device)
            probs = self.model(inputs).logits[0].float().softmax(-1)
            confidence, tags = probs.max(dim=-1)
            mentions = []
            current = []
            for (a, b), tag, prob in zip(offsets, tags.tolist(), confidence.tolist(), strict=True):
                if a == b or tag != 2:
                    current = []
                if a < b and tag:
                    if not current:
                        mentions.append(current)
                    current.append((a, b, prob))
            for mention in mentions:
                start, end = mention[0][0], mention[-1][1]
                if (start and text[start - 1].isalnum() and text[start].isalnum()) or (
                    end < len(text) and text[end - 1].isalnum() and text[end].isalnum()
                ):
                    continue
                name = text[start:end].strip()
                score = sum(p for _, _, p in mention) / len(mention)
                key = item_key(name)
                if key and (key not in found or score > found[key][1]):
                    found[key] = (name, score)
        return found

    def extract(self, text, generated_items):
        threshold = self.model.config.drink_threshold
        return [
            name
            for key, (name, confidence) in self.candidates(text).items()
            if confidence >= threshold or key in generated_items
        ]
