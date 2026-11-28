"""Fine-tune Gemma 3 on FoodExtract and reviewed A4B answers."""

import argparse
import ast
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from foodextract import extraction_prompt, extraction_target, load_splits, reviewed_rows

MODEL_NAME = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
MAX_LENGTH = 1024
TEACHER_COPIES = 4


def conversation(caption, reply):
    return {
        "prompt": extraction_prompt(caption),
        "completion": [{"role": "assistant", "content": reply}],
    }


def foodextract_example(row):
    # The published label is stored as a Python dictionary literal.
    label = ast.literal_eval(row["gpt-oss-120b-label"])
    return conversation(
        row["sequence"], extraction_target(label["food_items"], label["drink_items"])
    )


def prepare_data(splits, review_file, tokenizer):
    answers = reviewed_rows(review_file, splits["test"])
    synthetic = []
    for row in answers:
        example = conversation(row["sequence"], row["reply"])
        tokens = tokenizer.apply_chat_template(example["prompt"] + example["completion"])
        if len(tokens["input_ids"]) > MAX_LENGTH:
            raise ValueError(f"Teacher example exceeds {MAX_LENGTH} tokens: {row['sequence']!r}")
        synthetic.append(example)

    original = [foodextract_example(row) for row in splits["train"]]
    train = Dataset.from_list(original + synthetic * TEACHER_COPIES)
    validation = Dataset.from_list([foodextract_example(row) for row in splits["test"]])
    print(
        f"Training on {len(original)} FoodExtract captions + {len(synthetic)} reviewed answers "
        f"× {TEACHER_COPIES} = {len(train)} examples per epoch. "
        f"Holding out {len(validation)} FoodExtract captions.",
        flush=True,
    )
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing reviewed.jsonl")
    args = parser.parse_args()
    review_file = args.run_dir / "reviewed.jsonl"
    student = args.run_dir / "student"
    if student.exists():
        parser.error(
            f"{student} already exists. Use a fresh run directory for another training run."
        )
    if not review_file.is_file():
        parser.error(f"Missing {review_file}. Run just label and review the teacher answers first.")
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    train, validation = prepare_data(load_splits(), review_file, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    )

    # Publish one loadable student directory after training and saving both succeed.
    with TemporaryDirectory(dir=args.run_dir, prefix=".training-") as work:
        config = SFTConfig(
            output_dir=work,
            seed=42,
            num_train_epochs=3,
            learning_rate=5e-5,
            lr_scheduler_type="linear",
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            max_length=MAX_LENGTH,
            packing=False,
            completion_only_loss=True,
            train_sampling_strategy="group_by_length",
            optim="adamw_torch_fused",
            bf16=True,
            gradient_checkpointing=False,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=config,
            train_dataset=train,
            eval_dataset=validation,
            processing_class=tokenizer,
        )
        result = trainer.train()
        trainer.save_model()
        trainer.save_metrics("train", result.metrics)
        trainer.state.save_to_json(str(Path(work) / "trainer_state.json"))
        Path(work).rename(student)
    print(f"Saved Gemma 3 weights and tokenizer to {student}.")


if __name__ == "__main__":
    main()
