import argparse
import ast
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from trl import SFTConfig, SFTTrainer

from datasets import concatenate_datasets, load_dataset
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
    "--with-synthetic",
    action="store_true",
    help="Include the local synthetic captions in training.",
)
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU available")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
    dtype="auto",
    device_map="auto",
    attn_implementation="sdpa",
    #    attn_implementation="eager",
)

food_extract = load_dataset(
    "mrdbourke/FoodExtract-1k", revision="444b184ce8ae14735f2b8043359f87ddb4b8e3ef", split="train"
)

# FoodExtract publishes only a train split. Hold out 10% for validation.
splits = food_extract.train_test_split(test_size=0.1, seed=1)
splits = splits.map(sample_to_gemma_convo, batched=False)
train_dataset = splits["train"]
validation_dataset = splits["test"]

if args.with_synthetic:
    path = Path(__file__).parent / "datasets" / "synthetic-foodextract.jsonl"
    synthetic = load_dataset("json", data_files=str(path), split="train")
    synthetic = synthetic.map(
        extraction_example,
        input_columns=["sequence", "food_items", "drink_items"],
        remove_columns=["food_items", "drink_items"],
    )
    train_dataset = concatenate_datasets(
        [train_dataset.select_columns(synthetic.column_names), synthetic]
    )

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
BASE_LEARNING_RATE = 5e-5
BATCH_SIZE = 16

sft_config = SFTConfig(
    output_dir=CHECKPOINT_DIR_NAME,
    max_length=1024,  # Covers the full prompt and completion for every FoodExtract example.
    packing=False,
    num_train_epochs=3,  # Number of times our model will pass through all of the training data (you can alter this if you like)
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
    lr_scheduler_type="constant",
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
