import argparse

import torch
from trl.data_utils import common_prefix_length

from inference import checkpoint_directory, extraction_prompt, extraction_target, load_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Inspect Gemma's predictions given the expected reply so far."
    )
    parser.add_argument("checkpoint", type=checkpoint_directory)
    parser.add_argument("caption")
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
    args = parser.parse_args()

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
