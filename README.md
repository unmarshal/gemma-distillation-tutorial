# Teaching a Small Gemma Model to Extract Food and Drinks

This project builds on Daniel Bourke’s *Learn Hugging Face* tutorial on **offline
distillation**. Bourke used OpenAI’s `gpt-oss-120b` to label FoodExtract-1k with
food and drink items, then fine-tuned Gemma 3 270M to reproduce those answers.
[Read the original tutorial](https://www.learnhuggingface.com/notebooks/hugging_face_llm_full_fine_tune_tutorial).

For the caption “A thermos of mint tea sits beside two oat biscuits,” the expected
answer has two lines.

```text
food_items: ['oat biscuits']
drink_items: ['mint tea']
```

We wanted better drink precision. On our balanced set of 128 synthetic captions,
our earlier Gemma 3 checkpoint correctly identified only 57 of the 93 drinks it
predicted (61.3% precision), below our 70% target. It even listed coffee as a
drink in a caption about a coffee table. Gemma 4 A4B reached 89.8% drink precision
on the same captions, so we chose it as a second teacher.
[Drink precision experiments](reports/drink-precision.md)

We use A4B to label a fresh batch of synthetic training captions. We mix the
reviewed answers with the original `gpt-oss-120b` labels from the FoodExtract
training split and fine-tune Gemma 3 on both. At inference time, Gemma 3
generates both lists on its own.

## Set up the Spark

From the repository root, enter the Nix shell and install the pinned Python environment.

```sh
nix develop
just setup
```

The shell supplies `uv`, `just`, `hf`, and `pqrs`. uv manages CPython 3.12 and
installs the ARM64 CUDA 13 build of PyTorch against the Spark's NVIDIA driver.
The lockfile pins the corrected ARM64 cuSPARSELt wheel. [PyTorch packaging issue](https://github.com/pytorch/pytorch/issues/202632)

For first-time setup, request access to the student weights with your Hugging Face
account and run `hf auth login`. The first run fetches the pinned student revision
and FoodExtract dataset into the Hugging Face cache. [Gemma 3 270M IT](https://huggingface.co/google/gemma-3-270m-it) · [FoodExtract-1k](https://huggingface.co/datasets/mrdbourke/FoodExtract-1k)

The teacher uses the Spark's CUDA build of llama.cpp at
`~/git/llama.cpp/build-gpu/bin/llama-server` and the Q8_0 weights in
`~/models/gguf/gemma4-26b-a4b/`. On another Spark, set `LLAMA_SERVER` to
your CUDA-built binary and `A4B_GGUF` to the GGUF file. The teacher used here
was tested with llama.cpp revision `74bca3950054eed1795f525cb9cf06bfe796492d`.
If you need the weights, download the one text-model file.

```sh
hf download unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-Q8_0.gguf \
  --revision 033f1ad73e950e049fd521ae599b3e5573a1517d \
  --local-dir ~/models/gguf/gemma4-26b-a4b
```

## 1. Prepare the synthetic captions

The repo includes the 128 unlabeled captions for this tutorial, one JSON object
per line with a single `sequence` field. You can inspect the input before running
a model. [Teacher input](datasets/teacher-captions.jsonl)

```sh
head -3 datasets/teacher-captions.jsonl
```

We balanced the batch across four situations. You can use this prompt to
generate more captions.

> Write 128 original, natural image captions. Give me 32 with food only,
> 32 with drinks only, 32 with both, and 32 with neither. Vary length,
> voice, setting, and the order of items. Include ordinary
> meals and some cases where context matters, such as beer bread or an empty
> cider bottle. Make it clear what is present. Return JSON Lines with only a
> `sequence` field. Leave extraction to the labeler.

Keep evaluation captions out of this file. The labeler checks for normalized
duplicates within the batch and overlap with the held-out captions.

## 2. Ask the teacher for answers

In one dev-shell terminal, start A4B and wait for the model to load.

```sh
just teacher
```

In a second dev-shell terminal, run the labeler.

```sh
just label
```

It sends one caption at a time to llama.cpp on `127.0.0.1:8080` with greedy
decoding. You see each answer as it arrives. The finished batch goes into
`checkpoints/foodextract/answers.jsonl`. Each row contains the original
`sequence`, the teacher's two-line `reply`, and `"review": "pending"`.
You can now stop the teacher with Ctrl-C in the first terminal.

## 3. Review what the student will learn

```sh
just review
```

This opens `checkpoints/foodextract/reviewed.jsonl` in your editor. The first
invocation copies the raw answers. Later invocations reopen your working copy.
Read the caption alongside **both** lists. Mark each row `accept` or `reject`.
Training stops if any decisions are pending or an accepted reply is malformed.

The rule is to extract items actually present, preserve their specific names,
and omit quantities and vessels. “A cup of mint tea” contributes `mint tea`.
“There was supposed to be punch, but all we set out was carrot cake” contributes
only `carrot cake`. A4B once listed orange soda because a sign advertised it.
That row was rejected. The supplied review accepted 125 of 128 answers.
[Reviewed batch](datasets/a4b-teacher.jsonl) · [Prompt shared by teacher and student](foodextract.py)

If you have already reviewed this batch, place your existing `reviewed.jsonl`
in the run directory and continue at step 4. The repo includes the completed
review so you can also reproduce the training step directly.

```sh
mkdir -p checkpoints/foodextract
cp -n datasets/a4b-teacher.jsonl checkpoints/foodextract/reviewed.jsonl
```

## 4. Fine-tune the student

```sh
just train
```

Every run starts from Google's instruction-tuned `google/gemma-3-270m-it` at
revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`. FoodExtract revision
`444b184ce8ae14735f2b8043359f87ddb4b8e3ef` has 1,420 labeled captions.
We use the dataset's published `gpt-oss-120b-label` answers, split once with
seed 1, use 1,278 captions for training, and reserve 142 for validation.
Each accepted A4B answer appears four times per epoch so the smaller synthetic
batch contributes to the updates. With the supplied review, that makes
**1,278 + 4 × 125 = 1,778 examples per epoch**.

Both sources become the same kind of training example. The user message contains
the extraction instructions and caption. The assistant message contains the
expected two-line answer. TRL's `SFTTrainer` computes next-token cross-entropy
over the assistant completion. The caption provides context and its tokens are
masked out of the loss. Backpropagation updates all of Gemma 3's parameters.

The fixed recipe uses three epochs, batch size 16, bfloat16, SDPA, fused AdamW,
and a learning rate starting at 5e-5 and decaying linearly. Batches group examples
by length to reduce padding within the 1,024-token limit. The trainer reports
validation loss each epoch and saves the final weights and tokenizer in
`checkpoints/foodextract/student/`. [Training code](train.py)

## 5. Run and evaluate Gemma 3

```sh
just run "She poured ginger ale beside a plate of dumplings."
just evaluate
```

Evaluation uses the same prompt and greedy generation as `just run`. It grades the
142 FoodExtract validation captions and a separate set of 128 balanced synthetic
captions. **Both lists exact** counts captions where every expected item lands in
the correct category with no extras. Item precision measures how many predicted
items are correct. Recall measures how many expected items were recovered.
Matching ignores case, whitespace, ordering and duplicates. A malformed answer
fails exact match. [Synthetic evaluation set](datasets/foodextract-eval-128.jsonl)

To see why a score moved, open `foodextract-predictions.jsonl` or
`synthetic-predictions.jsonl` in the run directory. Each row includes the
caption, reference lists, and Gemma 3's actual reply. The two evaluation sets
cover different caption distributions, so read their scores separately.

With the supplied review, one Spark run completed 336 optimizer updates in
123 seconds of training. The resulting student produced the following scores.

| Evaluation captions | Both lists exact | Drink precision | Drink recall | Malformed replies |
|---|---:|---:|---:|---:|
| FoodExtract holdout | 82/142 (57.7%) | 10/16 (62.5%) | 10/30 (33.3%) | 11 |
| Balanced synthetic holdout | 82/128 (64.1%) | 57/69 (82.6%) | 57/93 (61.3%) | 1 |

All per-run files live under `checkpoints/foodextract/`. For another run,
set `FOODEXTRACT_RUN` to a fresh directory before starting. Labeling and training
protect existing answers and model weights. Earlier experiments and their
measurements are recorded in [reports](reports/).
