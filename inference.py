import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from foodextract import extraction_prompt


def checkpoint_directory(value):
    path = Path(value)
    if not (path / "config.json").is_file():
        raise argparse.ArgumentTypeError(f"expected a checkpoint containing config.json at {path}")
    return path


def load_checkpoint(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype="auto", device_map="auto"
    )
    return model, tokenizer


def extraction_pipeline(checkpoint):
    model, tokenizer = load_checkpoint(checkpoint)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    pipe.generation_config.update(
        max_new_tokens=256,
        max_length=None,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=50,
        disable_compile=True,
    )
    return pipe


def generate_extraction(pipe, caption):
    reply = pipe(
        extraction_prompt(caption),
        return_full_text=True,
        clean_up_tokenization_spaces=False,
        tokenizer_encode_kwargs={"enable_thinking": False},
    )
    # The chat pipeline uses the checkpoint's template to separate content from control tokens.
    return reply[0]["generated_text"][-1].get("content", "")


def main():
    parser = argparse.ArgumentParser(
        description="Extract food and drink items using a local SFT checkpoint."
    )
    parser.add_argument(
        "checkpoint", type=checkpoint_directory, help="Trainer checkpoint directory"
    )
    parser.add_argument("caption", help="Image caption to analyze")
    args = parser.parse_args()
    print(generate_extraction(extraction_pipeline(args.checkpoint), args.caption))


if __name__ == "__main__":
    main()
