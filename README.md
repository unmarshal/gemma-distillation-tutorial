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
Datasets loads the FoodExtract training split. The revisions are pinned in
`train.py`. Hugging Face caches the Hub files and the prepared dataset under
`~/.cache/huggingface/` by default. After a successful first run, you can use
`HF_HUB_OFFLINE=1 just train` in the dev shell.

To train with 48 additional synthetic captions, run this from the dev shell:

```sh
just train --with-synthetic
```

The examples in `datasets/synthetic-foodextract.jsonl` pair each caption with
food and drink lists. The script adds them to training after splitting FoodExtract,
evaluates on the same 142 real captions, and saves to `checkpoints/sdpa-synthetic/`.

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
