# FoodExtract validation on nonempty captions

This report records an earlier training procedure. Follow the [README](../README.md)
for the current pipeline.

The final synthetic-data checkpoint recovered 256 of 475 labeled food items and
14 of 30 labeled drinks, versus 151 and 9 for the final original checkpoint.
Both lists were exactly correct on 10 captions with synthetic training data and
9 without. Six of those captions were correct in both runs.

## Checkpoint comparison

The same 65 captions were scored in each row. Precision and recall pool item
counts across captions within each category. All values in the last four
columns are percentages.

| Training set | Epoch | Step | Both lists exact / 65 | Malformed / 65 | Food precision | Food recall | Drink precision | Drink recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 80 | 0 | 26 | 58.5 | 8.0 | 11.1 | 6.7 |
| +48 synthetic | 1 | 83 | 2 | 20 | 42.2 | 7.4 | 73.3 | 36.7 |
| Original | 2 | 160 | 7 | 10 | 67.8 | 41.7 | 0.0 | 0.0 |
| +48 synthetic | 2 | 166 | 4 | 24 | 71.5 | 36.4 | 43.8 | 23.3 |
| Original | 3 | 240 | 9 | 12 | 69.6 | 31.8 | 47.4 | 30.0 |
| +48 synthetic | 3 | 249 | 10 | 3 | 73.8 | 53.9 | 46.7 | 46.7 |

## What changed at epoch three

The synthetic run gained exact matches on validation rows 9, 14, 33 and 121
and lost them on rows 7, 20 and 110 (zero-based IDs in the original validation
split). For example, it correctly separated cake from cappuccino on row 14
and removed the sports drink from the food list on row 33. On row 7 it dropped
the expected pumpkin and returned two empty lists.

Rows 14 and 33 were the only mixed food-and-drink captions with 12 words or
fewer, counting whitespace-separated words. Exact matches on those two went
from 0 to 2. Across all 16 mixed captions they went from 1 to 2, with the
synthetic run losing row 20. The short mixed subset is too small to establish
a general improvement on short meals.

Both final checkpoints produced well-formed replies on the same 53 captions.
Within those 53, the original recovered 151 of 321 food items and the
synthetic checkpoint recovered 194. The food recall gain therefore includes
better extraction even on captions where both replies parsed successfully.

## Method and reproduction

FoodExtract revision `444b184ce8ae14735f2b8043359f87ddb4b8e3ef`, 10% validation
split, seed 1. Of the 142 validation captions, 44 had food only, 5 had drinks
only, and 16 had both. This comparison excludes the 77 empty references, so
false positives on those captions must be assessed separately. Both runs used
batch size 16, training seed 42 and constant learning rate 5e-5. The larger
training set took 83 optimizer steps per epoch, compared with 80.

Each checkpoint generated on the DGX Spark, one caption at a time, with the
same prompt, greedy decoding and 256-token output limit as `just run`. The
original step-240 replies came from the preceding full validation pass. Its
weights hash and every caption and reference were checked before reuse. All
other replies were generated for this comparison.

Exact match requires a valid two-line reply and identical sets in both
categories after case and whitespace normalization. Malformed replies fail
exact match and contribute zero predicted items. Their reference items still
count in the recall denominator. Precision measures the fraction of items in
accepted replies that match the reference.

```sh
just score --validate --nonempty checkpoints/sdpa/checkpoint-240
just score --validate --nonempty checkpoints/sdpa-synthetic/checkpoint-249
```

Each line in the [prediction file](foodextract-nonempty-predictions.jsonl)
contains the validation row ID, caption, reference and raw replies from all
six checkpoints.

| Checkpoint | SHA-256 of model.safetensors |
|---|---|
| sdpa/checkpoint-80 | `b789fb3280e54dd397859e9ab1fc70062c6a37364e04dabd9de93c087454137a` |
| sdpa-synthetic/checkpoint-83 | `7e0eb6eadac333e7ed260683278750060a52a50acf40fea59a8e10a552b8db7d` |
| sdpa/checkpoint-160 | `6052921e0cc85a2e33cc28b9288921490855e34ba1612cb67bb80b0730afb28f` |
| sdpa-synthetic/checkpoint-166 | `28d95ba517e7c7e4ebf16825918c46bb0c213dea21fcfa3b586851e8fb53808c` |
| sdpa/checkpoint-240 | `a2adcfcd21108b347543d4de80c0c9656d0e03fe4c3e60c35a2c975272cdbb98` |
| sdpa-synthetic/checkpoint-249 | `cb98e44169e01d66333fa206043a912f02b6139b5eed13acb68e764e250ba6b9` |
