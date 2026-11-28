# Gemma fine-tuning tutorial

Enter the development shell with `nix develop`, or run `direnv allow` if
you use direnv. Nix provides `uv`, the C compiler, `just`, the Hugging Face
CLI and `pqrs`.

## Set up Python on the DGX Spark

```sh
nix develop
just setup
uv run python
```

`just setup` uses uv-managed CPython 3.12.14 and installs the versions in
`uv.lock` into `.venv/`. This environment targets Linux ARM64 and uses the
Spark's NVIDIA driver. PyTorch comes from the official CUDA 13.0 wheel index.
Transformers provides `AutoTokenizer` and `AutoModelForCausalLM`, and PyArrow
reads the FoodExtract Parquet file.

Use `uv run python your_script.py` for scripts. To check GPU access from the shell:

```sh
uv run python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

The lockfile uses NVIDIA's `nvidia-cusparselt-cu13==0.8.1.post1` to correct
the ARM64 wheel tag. Its GPU library is byte-identical to 0.8.1. PyTorch
2.13.0 pins the original release, so `uv pip check` reports this version
difference. [Upstream packaging issue](https://github.com/pytorch/pytorch/issues/202632)

## Run the tutorial

Request access to [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it)
with your Hugging Face account. Once approved, use `hf auth login` in the
dev shell or supply an existing `HF_TOKEN` with read access to the model.

```sh
nix develop -c just train
```

On the first run, Transformers fetches the Gemma weights and tokenizer, and
Datasets loads the FoodExtract training split. The model revision is pinned in
`train.py` and the dataset revision in `foodextract.py`. Hugging Face caches the Hub files and the prepared dataset under
`~/.cache/huggingface/` by default. After a successful first run, you can use
`HF_HUB_OFFLINE=1 just train` in the dev shell.

To train with 48 additional synthetic captions, run this from the dev shell:

```sh
just train --with-synthetic
```

The examples in `datasets/synthetic-foodextract.jsonl` pair each caption with
food and drink lists. The script adds them to training after splitting FoodExtract,
evaluates on the same 142 FoodExtract validation captions, and saves to `checkpoints/sdpa-synthetic/`.

To compare two 32-caption drink supplements on top of those 48 examples:

```sh
just train --drink-experiment contrast
just train --drink-experiment positive
```

Both arms include the 16 captions in `datasets/drinks-served.jsonl`. The
contrast arm adds 16 paired examples with ingredients, condiments or empty
containers. The positive control adds 16 more captions with served drinks.
Checkpoints go to `checkpoints/sdpa-drinks-contrast/` and
`checkpoints/sdpa-drinks-positive/`, respectively.

To inspect the cached training shard from the dev shell:

```sh
shard=$(hf download mrdbourke/FoodExtract-1k data/train-00000-of-00001.parquet \
  --repo-type dataset --revision 444b184ce8ae14735f2b8043359f87ddb4b8e3ef --quiet)
pqrs schema "$shard"
```

## Try a trained checkpoint

From the dev shell, pass a saved checkpoint directory and a caption:

```sh
just run checkpoints/checkpoint-80 "A bowl of ramen and a glass of lemonade."
```

The script loads the weights and tokenizer from that directory. It uses the
training prompt and greedy decoding so you can compare checkpoints on the same caption.

## Inspect the loss for one caption

```sh
just score checkpoints/checkpoint-80 "A bowl of ramen and a glass of lemonade." --food ramen --drink lemonade
```

Give the expected extraction with `--food` and `--drink`. Repeat a flag for
multiple items or omit it for an empty list. Each row scores the next token
given the caption and all preceding **expected** tokens (teacher forcing).
The table includes the chat template's end-of-turn marker and final newline.
It reports the raw logit and the probability of the expected token across the
whole vocabulary. The per-token loss is `-ln(probability)`. The summary averages
that loss over the reply tokens and counts how often the top prediction matched.

The scorer zooms in on the expected token with the highest loss and shows the
assistant prefix and five most likely next tokens there. To explore another
row from the table, pass its position with `--at N`.
Change the checkpoint or caption to compare the scores. Use `just run` with
the same caption to see what happens when the model feeds back its own predictions.

## Validation on the held-out split

```sh
just score --validate checkpoints/sdpa/checkpoint-240
just score --validate --nonempty checkpoints/sdpa-synthetic/checkpoint-249
```

Validation uses the same greedy generation as `just run` on the trainer's 142
held-out captions. Use `--nonempty` to score the 65 captions whose reference
contains at least one food or drink. This subset measures extraction on positive
examples. Use the full split to also measure behavior on the 77 empty captions.

Each reply must contain two labeled lines in prompt order, each with a list of
item strings. Item matching ignores case, whitespace differences, order and
duplicates. A malformed reply fails exact match, recovers zero items and counts
as a miss for every reference item. The scorer reports the malformed count,
exact matches, per-category item precision and recall pooled over the captions,
and mean per-caption F1. When both prediction and reference are empty for a
category, a valid reply scores 1 for that category's per-caption F1.

The [six-checkpoint comparison](reports/foodextract-nonempty.md) includes
the per-epoch metrics and paired predictions from the original and synthetic runs.

Use `--save-predictions FILE` with `--validate` to save one JSON object per
caption with its reference items and raw reply. Omit `--nonempty` when
measuring drink precision across the full split. The [drink experiment](reports/drink-precision.md)
compares the original 48 synthetic examples with both drink supplements.

## Continue training standalone Gemma

Start from the original 48-example synthetic checkpoint. This run adds 492
two-photo examples built from the existing training captions and their labels.
It updates the Gemma weights for two more epochs and writes a separate run to
`checkpoints/gemma-paired/`.

```sh
just train --continue-with-pairs checkpoints/sdpa-synthetic/checkpoint-249
just score --validate checkpoints/gemma-paired/checkpoint-228
just score --validate --examples datasets/drinks-check.jsonl checkpoints/gemma-paired/checkpoint-228
just score --validate --examples datasets/foodextract-eval-128.jsonl checkpoints/gemma-paired/checkpoint-228
```

`datasets/drinks-check.jsonl` is a fixed set of 32 hand-written evaluation
captions. The ordinary `just run CHECKPOINT CAPTION` command runs Gemma alone.
Step 228 reached 81.0% drink precision on the 142 FoodExtract validation captions,
80.8% on the 32-caption check, and 61.3% on the separate 128-caption synthetic
evaluation. [Results and paired comparisons](reports/drink-precision.md)

## Extract drinks with RoBERTa alongside Gemma

The optional RoBERTa classifier copies drink names from the caption. A drink
must be a complete span proposed by the classifier. It is accepted when
the classifier exceeds its calibrated threshold or Gemma also names the drink.
Gemma supplies the food list. Malformed Gemma replies still fail validation.

```sh
uv run python train_drinks.py checkpoints/roberta-drinks-synthetic --with-synthetic
just run checkpoints/sdpa-synthetic/checkpoint-249 "A bowl of ramen and a glass of lemonade." \
  --drink-extractor checkpoints/roberta-drinks-synthetic
just score --validate checkpoints/sdpa-synthetic/checkpoint-249 \
  --drink-extractor checkpoints/roberta-drinks-synthetic
```

The classifier trains and calibrates on separate partitions of the original
training split. With the original 48-example synthetic Gemma checkpoint this
pipeline recovered 18 of 30 reference drinks with 5 false drink items across
the 142 validation captions. The [experiment report](reports/drink-precision.md)
includes raw Gemma results and per-caption predictions.
