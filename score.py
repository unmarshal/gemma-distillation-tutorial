import argparse
import ast
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from trl.data_utils import common_prefix_length

from drink_spans import DrinkExtractor
from foodextract import CATEGORIES, load_splits, normalized_items, parse_items
from inference import (
    checkpoint_directory,
    extraction_pipeline,
    extraction_prompt,
    extraction_target,
    generate_extraction,
    load_checkpoint,
)


@dataclass
class ItemScores:
    matched: int = 0
    predicted: int = 0
    expected: int = 0
    exact: int = 0
    sum_f1: float = 0.0

    def add(self, expected, predicted):
        self.expected += len(expected)
        if predicted is None:
            return
        matched = len(expected & predicted)
        self.matched += matched
        self.predicted += len(predicted)
        self.exact += int(expected == predicted)
        total = len(expected) + len(predicted)
        self.sum_f1 += 2 * matched / total if total else 1.0


def load_validation_examples():
    """The same 10% holdout the trainer uses (seed=1 on the FoodExtract split)."""
    splits = load_splits()
    examples = []
    for sample in splits["test"]:
        label = ast.literal_eval(sample["gpt-oss-120b-label"])
        examples.append(
            {
                "sequence": sample["sequence"],
                "food_items": label["food_items"],
                "drink_items": label["drink_items"],
            }
        )
    return examples


def validation_scores(examples, replies):
    by_category = {key: ItemScores() for key in CATEGORIES}
    exact = malformed = 0
    misses = Counter()
    for ex, reply in zip(examples, replies, strict=True):
        expected = {key: normalized_items(ex[key]) for key in CATEGORIES}
        parsed = parse_items(reply)
        malformed += int(parsed is None)
        exact += int(parsed == expected)
        for key in CATEGORIES:
            predicted = parsed[key] if parsed is not None else None
            by_category[key].add(expected[key], predicted)
            for item in expected[key] - (predicted or set()):
                misses[f"{key}: {item}"] += 1
    return exact, malformed, by_category, misses


@torch.inference_mode()
def run_validation(args):
    if args.examples:
        examples = [
            json.loads(line) for line in args.examples.read_text().splitlines() if line.strip()
        ]
        source = str(args.examples)
    else:
        examples = load_validation_examples()
        source = "FoodExtract holdout"
    if args.nonempty:
        examples = [ex for ex in examples if ex["food_items"] or ex["drink_items"]]
    if not examples:
        raise ValueError(f"No examples to evaluate from {source}")
    pipe = extraction_pipeline(args.checkpoint)
    drinks = DrinkExtractor.load(args.drink_extractor) if args.drink_extractor else None
    replies = [generate_extraction(pipe, ex["sequence"], drinks) for ex in examples]
    if args.save_predictions:
        with args.save_predictions.open("w", encoding="utf-8") as output:
            for example, reply in zip(examples, replies, strict=True):
                output.write(json.dumps({**example, "reply": reply}, ensure_ascii=False) + "\n")
    exact, malformed, by_category, misses = validation_scores(examples, replies)
    n = len(examples)
    print(f"Evaluation on {n} captions from {source} (greedy generation)")
    print(f"  Both lists exact: {exact}/{n} ({exact / n:.1%})")
    print(f"  Malformed replies: {malformed}/{n}")
    for key, scores in by_category.items():
        precision = f"{scores.matched / scores.predicted:.1%}" if scores.predicted else "n/a"
        recall = f"{scores.matched / scores.expected:.1%}" if scores.expected else "n/a"
        print(
            f"  {key}: {scores.exact}/{n} exact; item precision {precision} ({scores.matched}/{scores.predicted}), "
            f"recall {recall} ({scores.matched}/{scores.expected}), "
            f"mean per-caption F1 {scores.sum_f1 / n:.3f}"
        )
    print("  Most missed expected items:")
    for item, count in misses.most_common(10):
        print(f"    {count:3d}x  {item}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Inspect Gemma's predictions given the expected reply so far."
    )
    parser.add_argument("checkpoint", type=checkpoint_directory)
    parser.add_argument("caption", nargs="?", default=None)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Generate on the held-out split and report extraction metrics",
    )
    parser.add_argument(
        "--food", action="append", default=[], help="Expected food item (repeat for multiple items)"
    )
    parser.add_argument(
        "--drink",
        action="append",
        default=[],
        help="Expected drink item (repeat for multiple items)",
    )
    parser.add_argument(
        "--at",
        type=int,
        help="Inspect this 1-based reply position (default: the highest-loss token)",
    )
    parser.add_argument(
        "--nonempty",
        action="store_true",
        help="Validate only captions with a labeled food or drink",
    )
    parser.add_argument(
        "--examples",
        type=Path,
        metavar="JSONL",
        help="With --validate, evaluate a local file with sequence, food_items and drink_items",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        metavar="FILE",
        help="Write the validation captions, reference items and raw replies as JSON Lines",
    )
    parser.add_argument(
        "--drink-extractor",
        type=checkpoint_directory,
        help="Use a trained beverage span classifier during validation",
    )
    args = parser.parse_args()
    if args.drink_extractor and not args.validate:
        parser.error("--drink-extractor requires --validate")

    if args.nonempty and not args.validate:
        parser.error("--nonempty requires --validate")
    if args.examples and not args.validate:
        parser.error("--examples requires --validate")
    if args.save_predictions and not args.validate:
        parser.error("--save-predictions requires --validate")
    if args.validate:
        run_validation(args)
        return

    if args.caption is None:
        parser.error("a caption is required unless --validate is given")

    model, tokenizer = load_checkpoint(args.checkpoint)
    prompt = extraction_prompt(args.caption)
    reply = extraction_target(args.food, args.drink)
    chat = prompt + [{"role": "assistant", "content": reply}]
    prompt_ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)["input_ids"]
    chat_ids = tokenizer.apply_chat_template(chat)["input_ids"]
    start = common_prefix_length(prompt_ids, chat_ids)
    targets = chat_ids[start:]
    if args.at is not None and not 1 <= args.at <= len(targets):
        parser.error(f"--at must be between 1 and {len(targets)} for this reply")

    # The logit immediately before a target token predicts that token.
    inputs = torch.tensor([chat_ids[:-1]], device=model.device)
    logits = model(inputs, logits_to_keep=len(targets), use_cache=False).logits[0].float()
    log_probs = logits.log_softmax(dim=-1)
    positions = torch.arange(len(targets), device=logits.device)
    target_ids = torch.tensor(targets, device=logits.device)
    target_logits = logits[positions, target_ids].tolist()
    losses = -log_probs[positions, target_ids]
    loss_values = losses.tolist()
    probs = (-losses).exp().tolist()
    predictions = logits.argmax(dim=-1).tolist()

    print(f"Expected reply:\n{reply}\n")
    print(
        f"{'pos':>3}  {'expected token':<20} {'top prediction':<20} "
        f"{'logit(expected)':>15} {'P(expected)':>12} {'loss':>9}"
    )
    for i, (expected, predicted) in enumerate(zip(targets, predictions)):
        expected_token = repr(tokenizer.convert_ids_to_tokens(expected))
        top_token = repr(tokenizer.convert_ids_to_tokens(predicted))
        print(
            f"{i + 1:3}  {expected_token:<20} {top_token:<20} "
            f"{target_logits[i]:15.3f} {probs[i]:12.6g} {loss_values[i]:9.4f}"
        )

    correct = sum(a == b for a, b in zip(targets, predictions))
    print(
        f"\nMean cross-entropy: {losses.mean().item():.4f} nats    "
        f"Token accuracy: {correct}/{len(targets)} ({correct / len(targets):.1%})"
    )
    if args.at is None:
        row = loss_values.index(max(loss_values))
        heading = "Highest-loss position"
    else:
        row = args.at - 1
        heading = "Selected position"
    token = tokenizer.convert_ids_to_tokens(targets[row])
    print(f"\n{heading} {row + 1} (expected {token!r}, loss {loss_values[row]:.4f})")
    print(f"Assistant prefix: {tokenizer.decode(targets[:row])!r}")
    print(f"{'candidate':<20} {'logit':>9} {'probability':>12}")
    top_ids = logits[row].topk(5).indices
    top_logits = logits[row, top_ids].tolist()
    top_probs = log_probs[row, top_ids].exp().tolist()
    for token, logit, prob in zip(
        tokenizer.convert_ids_to_tokens(top_ids.tolist()), top_logits, top_probs
    ):
        print(f"{token!r:<20} {logit:9.3f} {prob:12.6g}")


if __name__ == "__main__":
    main()
