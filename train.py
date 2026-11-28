import argparse
import ast
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from trl import SFTConfig, SFTTrainer

from datasets import Dataset, concatenate_datasets, load_dataset
from foodextract import load_splits, paired_training_captions
from inference import extraction_prompt, extraction_target

MODEL_NAME = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"


def extraction_example(sequence, food_items, drink_items):
    target = extraction_target(food_items, drink_items)
    return {
        "prompt": extraction_prompt(sequence),
        "completion": [{"role": "assistant", "content": target}],
    }


def sample_to_gemma_convo(sample):
    # FoodExtract stores the structured label as a Python dictionary literal.
    label = ast.literal_eval(sample["gpt-oss-120b-label"])
    return extraction_example(sample["sequence"], label["food_items"], label["drink_items"])


parser = argparse.ArgumentParser(description="Fine-tune Gemma on FoodExtract.")
parser.add_argument(
    "--continue-with-pairs",
    type=Path,
    metavar="CHECKPOINT",
    help="Continue Gemma SFT with two-photo examples composed from the training split.",
)
parser.add_argument(
    "--with-synthetic",
    action="store_true",
    help="Include the local synthetic captions in training.",
)
parser.add_argument(
    "--drink-experiment",
    choices=("contrast", "positive"),
    help="Include the original synthetic set and one matched 32-caption drink supplement.",
)
args = parser.parse_args()
if args.continue_with_pairs and args.drink_experiment:
    parser.error("--continue-with-pairs and --drink-experiment are separate experiments")

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU available")

model_source = args.continue_with_pairs or MODEL_NAME
source_args = (
    {"local_files_only": True} if args.continue_with_pairs else {"revision": MODEL_REVISION}
)
tokenizer = AutoTokenizer.from_pretrained(model_source, **source_args)
model = AutoModelForCausalLM.from_pretrained(
    model_source,
    **source_args,
    dtype="auto",
    device_map="auto",
    attn_implementation="sdpa",
    #    attn_implementation="eager",
)

raw = load_splits()
splits = raw.map(sample_to_gemma_convo, batched=False)
train_dataset = splits["train"]
validation_dataset = splits["test"]

if args.with_synthetic or args.drink_experiment or args.continue_with_pairs:
    data_dir = Path(__file__).parent / "datasets"
    files = [data_dir / "synthetic-foodextract.jsonl"]
    if args.drink_experiment:
        files.extend(
            [data_dir / "drinks-served.jsonl", data_dir / f"drinks-{args.drink_experiment}.jsonl"]
        )
    synthetic = load_dataset("json", data_files=[str(path) for path in files], split="train")
    synthetic = synthetic.map(
        extraction_example,
        input_columns=["sequence", "food_items", "drink_items"],
        remove_columns=["food_items", "drink_items"],
    )
    train_dataset = concatenate_datasets(
        [train_dataset.select_columns(synthetic.column_names), synthetic]
    )

if args.continue_with_pairs:
    examples = []
    for pair in paired_training_captions(raw["train"]):
        example = extraction_example(**pair)
        tokens = tokenizer.apply_chat_template(example["prompt"] + example["completion"])
        if len(tokens["input_ids"]) <= 1024:
            examples.append({"sequence": pair["sequence"], **example})
    paired = Dataset.from_list(examples)
    train_dataset = concatenate_datasets(
        [train_dataset, paired.select_columns(train_dataset.column_names)]
    )
    print(f"Added {len(paired)} training-only caption pairs.")

print(f"Prepared {len(train_dataset)} training and {len(validation_dataset)} validation examples.")

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
pipe.generation_config.update(max_new_tokens=256, max_length=None, disable_compile=True)
sample = random.choice(train_dataset)
outputs = pipe(sample["prompt"], return_full_text=False, clean_up_tokenization_spaces=False)
print(f"Caption: {sample['sequence']}")
print(f"Expected:\n{sample['completion'][0]['content']}")
print(f"Model reply:\n{outputs[0]['generated_text']}")

##
# SFT Config
##

torch_dtype = model.dtype

CHECKPOINT_DIR_NAME = (
    "./checkpoints/sdpa-synthetic" if args.with_synthetic else "./checkpoints/sdpa"
)
if args.drink_experiment:
    CHECKPOINT_DIR_NAME = f"./checkpoints/sdpa-drinks-{args.drink_experiment}"
if args.continue_with_pairs:
    CHECKPOINT_DIR_NAME = "./checkpoints/gemma-paired"
BASE_LEARNING_RATE = 2e-5 if args.continue_with_pairs else 5e-5
BATCH_SIZE = 16

sft_config = SFTConfig(
    output_dir=CHECKPOINT_DIR_NAME,
    max_length=1024,  # Covers the full prompt and completion for every FoodExtract example.
    packing=False,
    num_train_epochs=2 if args.continue_with_pairs else 3,
    per_device_train_batch_size=BATCH_SIZE,  # Note: you can change this depending on the amount of VRAM your GPU has
    per_device_eval_batch_size=BATCH_SIZE,
    completion_only_loss=True,  # we want our model to only learn how to *complete* / generate the output tokens given the input tokens
    gradient_checkpointing=False,
    optim="adamw_torch_fused",  # Note: if you try "adamw", you will get an error
    logging_steps=1,
    save_strategy="epoch",  # Save our model every epoch
    eval_strategy="epoch",  # Evaluate our model every epoch
    learning_rate=BASE_LEARNING_RATE,
    fp16=(torch_dtype == torch.float16),
    bf16=(torch_dtype == torch.bfloat16),
    load_best_model_at_end=True,
    metric_for_best_model="mean_token_accuracy",
    # Batch similar-length examples together so the GPU processes fewer padding tokens.
    train_sampling_strategy="group_by_length",
    greater_is_better=True,
    lr_scheduler_type="linear" if args.continue_with_pairs else "constant",
    push_to_hub=False,  # Optionally push our model directly to Hugging Face Hub
    report_to="none",  # Optionally save our models training metrics to a logging service
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
)

result = trainer.train()

print(result.global_step)
print(result.training_loss)
