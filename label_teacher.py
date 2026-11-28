"""Collect A4B answers for offline distillation of the extraction task."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from foodextract import checked_rows, extraction_prompt, held_out_captions, json_rows, load_splits

TEACHER_ALIAS = "gemma4_a4b_q8"


def teacher_reply(url, caption):
    body = {
        "model": TEACHER_ALIAS,
        "messages": extraction_prompt(caption),
        "temperature": 0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Incomplete teacher generation for {caption!r}")
    return choice["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captions", type=Path, help="JSONL with a sequence field per caption")
    parser.add_argument("output", type=Path, help="New JSONL file to review")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    args = parser.parse_args()
    held_out = held_out_captions(load_splits()["test"])
    rows = list(checked_rows(json_rows(args.captions), held_out))
    if not rows or args.output.exists():
        parser.error("Provide a nonempty caption file and a new output path")
    # Publish a complete batch for review, even when two jobs use the same destination.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent) as output:
        for index, row in enumerate(rows, start=1):
            caption = row["sequence"]
            reply = teacher_reply(args.url, caption)
            print(f"[{index}/{len(rows)}] {caption}\n{reply}\n", flush=True)
            answer = {"sequence": caption, "reply": reply, "review": "pending"}
            output.write(json.dumps(answer, ensure_ascii=False) + "\n")
        output.flush()
        args.output.hardlink_to(output.name)


if __name__ == "__main__":
    main()
