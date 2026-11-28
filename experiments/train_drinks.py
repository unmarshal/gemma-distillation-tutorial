"""Fit a beverage span classifier and select its cutoff within the training split."""

import argparse
import ast
import hashlib
import json
from itertools import groupby
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
    set_seed,
)

from experiments.drink_spans import DrinkExtractor, drink_offsets, encode_caption, token_labels
from foodextract import item_key, load_splits

ENCODER = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def training_data(tokenizer, with_synthetic):
    train = load_splits()["train"]
    fitting, calibration = [], []
    for row in train:
        text = row["sequence"]
        drinks = ast.literal_eval(row["gpt-oss-120b-label"])["drink_items"]
        # Identical captions go to the same inner split, regardless of row order.
        bucket = int.from_bytes(hashlib.sha256(item_key(text).encode()).digest()[:4], "big") % 4
        if bucket == 0:
            calibration.append((text, {item_key(item) for item in drinks}))
        else:
            fitting.append((text, drinks))
    if with_synthetic:
        data = Path(__file__).parent / "datasets"
        for filename in (
            "synthetic-foodextract.jsonl",
            "drinks-served.jsonl",
            "drinks-contrast.jsonl",
            "drinks-positive.jsonl",
        ):
            for line in (data / filename).read_text().splitlines():
                example = json.loads(line)
                fitting.append((example["sequence"], example["drink_items"]))
    windows = []
    for text, drinks in fitting:
        mentions = drink_offsets(text, drinks)
        encoded = encode_caption(tokenizer, text)
        for ids, offsets in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
            labels = token_labels(offsets, mentions)
            window = {"input_ids": ids, "labels": labels}
            windows.extend([window] * (3 if 1 in labels else 1))
    return windows, calibration


def choose_cutoff(extractor, calibration):
    ranked = []
    total = sum(len(gold) for _, gold in calibration)
    for text, gold in calibration:
        for item, (_, confidence) in extractor.candidates(text).items():
            ranked.append((confidence, item in gold))
    best = ((False, 0.0, 0.0), dict(cutoff=1.0, correct=0, predicted=0, reference=total))
    count = correct = 0
    for cutoff, tied in groupby(sorted(ranked, reverse=True), key=lambda entry: entry[0]):
        for _, matched in tied:
            count += 1
            correct += matched
        precision = correct / count
        recall = correct / total
        passes = precision >= 0.80 and count >= 10
        # Prefer recall above the precision target. Before it is met, favor precision.
        f_half = 1.25 * correct / (count + 0.25 * total)
        key = (passes, recall if passes else f_half, precision)
        if key > best[0]:
            best = (key, dict(cutoff=cutoff, correct=correct, predicted=count, reference=total))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--with-synthetic",
        action="store_true",
        help="Include all 96 local examples in the fitting partition",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("training requires CUDA")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    model = AutoModelForTokenClassification.from_pretrained(
        ENCODER,
        revision=REVISION,
        num_labels=3,
        id2label={0: "O", 1: "B-drink", 2: "I-drink"},
        label2id={"O": 0, "B-drink": 1, "I-drink": 2},
    ).cuda()
    examples, calibration = training_data(tokenizer, args.with_synthetic)
    batches = DataLoader(
        examples,
        batch_size=12,
        shuffle=True,
        collate_fn=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
    epochs = 6
    steps = len(batches) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    weights = torch.tensor([1.0, 4.0, 4.0], device="cuda")
    print(
        f"{len(examples)} training windows with positive oversampling, {len(calibration)} calibration captions",
        flush=True,
    )
    best_key = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in batches:
            batch = batch.to(model.device)
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), labels.flatten(), weight=weights
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        model.eval()
        key, stats = choose_cutoff(DrinkExtractor(model, tokenizer), calibration)
        history.append(dict(epoch=epoch, **stats))
        print(history[-1], flush=True)
        if best_key is None or key > best_key:
            best_key = key
            model.config.drink_threshold = stats["cutoff"]
            model.config.drink_calibration_epoch = epoch
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)
        (args.output / "calibration.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
