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
nix develop -c just run
```

On the first run, Transformers fetches the Gemma weights and tokenizer, and
Datasets loads the FoodExtract training split. The revisions are pinned in
`main.py`. Hugging Face caches the Hub files and the prepared dataset under
`~/.cache/huggingface/` by default. After a successful first run, you can use
`HF_HUB_OFFLINE=1 just run` in the dev shell.

To inspect the cached training shard from the dev shell:

```sh
shard=$(hf download mrdbourke/FoodExtract-1k data/train-00000-of-00001.parquet \
  --repo-type dataset --revision 444b184ce8ae14735f2b8043359f87ddb4b8e3ef --quiet)
pqrs schema "$shard"
```
