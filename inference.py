import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

EXTRACTION_INSTRUCTIONS = """Extract the food and drink items from the image caption.
Return exactly two lines in the format below. Use [] for a category with no items.

Input text: Hello my name is Daniel.
Output:
food_items: []
drink_items: []

Input text: A plate of rice cakes, salmon, cottage cheese and small cherry tomatoes with a cup of tea.
Output:
food_items: ['rice cakes', 'salmon', 'cottage cheese', 'cherry tomatoes']
drink_items: ['cup of tea']

Return only the formatted output and nothing else."""


def extraction_prompt(caption):
    content = f"{EXTRACTION_INSTRUCTIONS}\n\nTarget input text: {caption}"
    return [{"role": "user", "content": content}]


def extraction_target(food_items, drink_items):
    return f"food_items: {food_items}\ndrink_items: {drink_items}"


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


def main():
    parser = argparse.ArgumentParser(
        description="Extract food and drink items using a local SFT checkpoint."
    )
    parser.add_argument(
        "checkpoint", type=checkpoint_directory, help="Trainer checkpoint directory"
    )
    parser.add_argument("caption", help="Image caption to analyze")
    args = parser.parse_args()
    model, tokenizer = load_checkpoint(args.checkpoint)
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
    reply = pipe(
        extraction_prompt(args.caption), return_full_text=False, clean_up_tokenization_spaces=False
    )
    print(reply[0]["generated_text"])


if __name__ == "__main__":
    main()
