# Drink extraction on the full FoodExtract validation split

Historical experiment record. The commands and prompts below refer to the
versions used for those measurements. The current tutorial is in the [README](../README.md).

## A4B distillation into Gemma 3

We wrote 128 training-only captions and sent their text to the local Gemma 4
26B A4B IT Q8 teacher with greedy decoding. Its labeling prompt asks for the
actual food or beverage name, including its variety and omitting the serving
vessel. I checked every generated pair of lists against its caption. Three
answers failed review. A4B picked up soda on a sign, omitted a waffle and
reported cherries in a drawing. All raw answers and decisions are in the
[reviewed batch](../datasets/a4b-teacher.jsonl).

The 125 accepted captions comprised 32 drink-only, 32 mixed, 30 food-only and
31 empty examples. None duplicated a caption in the replay data or the three
evaluation sets after case and whitespace normalization. The maximum word
trigram Jaccard similarity between a new caption and any evaluation caption
was 0.10. The evaluation sets have been used in earlier experiments.

Both training runs started at `gemma-paired/checkpoint-228` with a fresh
optimizer. Both included the 1,278 original training captions and the 48
earlier synthetic ones. The distillation run added the 125 accepted answers
four times each. The replay control filled those 500 slots by sampling from
the original 1,326 examples with replacement (seed 42). Each ran one epoch,
115 full-parameter updates with batch size 16 and a linear learning-rate
schedule starting at 1.5e-5. We scored the final checkpoints by standalone
greedy generation using the same student prompt and parser.

```sh
just train --distill-from checkpoints/gemma-paired/checkpoint-228
just train --distill-from checkpoints/gemma-paired/checkpoint-228 --replay-control
```

| Evaluation set | Gemma 3 weights | Both lists exact | Drink precision | Drink recall | Drink predicted on drink-free captions |
|---|---|---:|---:|---:|---:|
| Balanced 128 | Starting checkpoint | 59/128 | 57/93 (61.3%) | 57/93 (61.3%) | 18/64 |
| Balanced 128 | Replay control | 66/128 | 63/91 (69.2%) | 63/93 (67.7%) | 15/64 |
| Balanced 128 | A4B-distilled | 82/128 | 60/72 (83.3%) | 60/93 (64.5%) | 5/64 |
| FoodExtract | Starting checkpoint | 87/142 | 17/21 (81.0%) | 17/30 (56.7%) | 1/121 |
| FoodExtract | Replay control | 88/142 | 13/19 (68.4%) | 13/30 (43.3%) | 0/121 |
| FoodExtract | A4B-distilled | 86/142 | 14/23 (60.9%) | 14/30 (46.7%) | 0/121 |
| Short 32 | Starting checkpoint | 20/32 | 21/26 (80.8%) | 21/23 (91.3%) | 3/12 |
| Short 32 | Replay control | 21/32 | 17/23 (73.9%) | 17/23 (73.9%) | 2/12 |
| Short 32 | A4B-distilled | 22/32 | 16/21 (76.2%) | 16/23 (69.6%) | 1/12 |

On the balanced set, drinks invented from empty containers or incidental
words became less common. For the caption about tuna sandwiches in an empty
tea tin, the starting model extracted the sandwiches and added tea. The
distilled student extracted just the sandwiches. It also made fewer food
predictions and missed six more reference food items (91/111 recovered,
down from 97/111). A4B itself reached 116/128 fully correct on this set.

FoodExtract drink recall fell by three items, including a drop from 5/10
to 3/10 on the subset tagged real. The distilled model also missed five more
drinks on the 32-caption check. The clearest gain in this run was drink
precision on the balanced synthetic captions. The comparison uses one seed
and measures the combined effect of the new captions, reviewed labels and
their sampling weight. [Balanced replies](foodextract-eval-128-predictions.jsonl)
· [FoodExtract replies](drink-precision-predictions.jsonl) · [Short-caption replies](drinks-check-predictions.jsonl)

## Improving standalone Gemma

Starting at `sdpa-synthetic/checkpoint-249`, we continued full-parameter SFT on the 1,278 FoodExtract training captions, the original 48 synthetic captions, and 492 new pairs. Each pair describes two photos and combines their existing labels in caption order. A pair contains a labeled drink in 328 cases and no labeled drink in 164 cases. The learning rate decreased linearly from 2e-5 over 228 updates at batch size 16. All three checkpoints below use identical prompts, greedy decoding and the same strict parser. Gemma generates both lists in one pass.

| Gemma weights | Correct / predicted drinks | Drink precision | Drink recall (of 30) | Food precision | Food recall | Both lists exact (of 142) | Malformed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting checkpoint | 14 / 30 | 46.7% | 46.7% | 72.7% | 53.9% | 84 | 3 |
| One additional epoch, step 114 | 15 / 20 | 75.0% | 50.0% | 66.4% | 48.6% | 86 | 9 |
| Two additional epochs, step 228 | 17 / 21 | 81.0% | 56.7% | 69.9% | 57.3% | 87 | 7 |

We selected step 228 for its higher drink precision and recall. It predicted a drink on 1 of 44 food-only captions, down from 8. The starting and selected checkpoints both predicted zero drinks on the 77 empty references. On the 135 captions where both produced valid replies, Gemma improved from 12/25 correct drink predictions to 17/21, against the same 25 labeled drinks. The experiment measures the combined effect of additional training, paired captions and the new learning-rate schedule.

We also wrote and froze 32 fresh captions before training. These are short, hand-written scenarios including drinks, food and empty vessels. None duplicates a training or FoodExtract validation caption after case and whitespace normalization. They were reserved for checking the selected checkpoint.

| Gemma weights on fresh captions | Correct / predicted drinks | Drink precision | Drink recall (of 23) | Both lists exact (of 32) |
|---|---:|---:|---:|---:|
| Starting checkpoint | 15 / 25 | 60.0% | 65.2% | 14 |
| Selected step 228 | 21 / 26 | 80.8% | 91.3% | 20 |

These short captions test a different distribution from the long FoodExtract captions. Both models generated valid replies for all 32. [Fresh captions and paired replies](drinks-check-predictions.jsonl)

### Fresh 128-caption evaluation

Both existing Gemma checkpoints generated replies to the same 128 synthetic captions using the standard greedy scorer. The dataset was fixed after training and checkpoint selection. It has 32 captions in each of four groups (food only, drinks only, both, neither), with 93 reference drink items and 111 food items in total. This mix deliberately tests drink words on objects such as empty containers and signs.

| Standalone Gemma | Drink precision | Drink recall | Food precision | Food recall | Both lists exact |
|---|---:|---:|---:|---:|---:|
| Starting checkpoint (249) | 49/88 (55.7%) | 49/93 (52.7%) | 94/156 (60.3%) | 94/111 (84.7%) | 55/128 (43.0%) |
| Continued checkpoint (228) | 57/93 (61.3%) | 57/93 (61.3%) | 97/147 (66.0%) | 97/111 (87.4%) | 59/128 (46.1%) |

Both checkpoints returned valid replies throughout. On the 25 captions with multiple drinks, the number of entirely correct drink lists rose from 3 to 11, and the number of matching drink items rose from 26 to 36 out of 54. For example, only the continued checkpoint returned both cream soda and sarsaparilla. On the 39 single-drink captions, the number of recovered drinks fell from 23 to 21.

On the 64 captions with no labeled drink, the starting checkpoint predicted drinks on 17 and the continued checkpoint on 18. Both reported coffee for a coffee table and water for an empty water bottle. The continued checkpoint also reported milk for a milk crate containing ice skates. Its observed drink precision fell short of the 70% target on this set. The paired precision gain was 5.6 percentage points, with an approximate 95% percentile bootstrap interval of −1.7 to +13.5 points (10,000 paired caption resamples within the four groups, seed 42).

```sh
just score --validate --examples datasets/foodextract-eval-128.jsonl checkpoints/sdpa-synthetic/checkpoint-249
just score --validate --examples datasets/foodextract-eval-128.jsonl checkpoints/gemma-paired/checkpoint-228
```

The evaluation file had SHA-256 `b4fc7c92b7b7f8d538a7c40461c881c4cbd36ac8e586f0871d2c7551534330ce` for both runs. [Evaluation captions and labels](../datasets/foodextract-eval-128.jsonl) · [Paired model replies](foodextract-eval-128-predictions.jsonl)

### Stock Gemma 4 E2B versus tuned Gemma 3 270M

We downloaded `google/gemma-4-E2B-it` revision `4adf15748de9e1a0097b6274cee9c15836c41c37` and used its released weights directly. Both models received the original extraction instructions and examples through their own chat templates. We used greedy decoding, thinking disabled and a 256-token output cap. The scorer compared each model's assistant content with the same frozen references and two-line parser.

| Model | Drink precision | Drink recall | Food precision | Food recall | Both lists exact | Drink predicted on drink-free captions |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Gemma 3 270M (step 228) | 57/93 (61.3%) | 57/93 (61.3%) | 97/147 (66.0%) | 97/111 (87.4%) | 59/128 | 18/64 |
| Stock Gemma 4 E2B IT | 74/99 (74.7%) | 74/93 (79.6%) | 108/130 (83.1%) | 108/111 (97.3%) | 90/128 | 12/64 |

Both produced 128 valid replies. Gemma 4 recovered 17 additional drinks and produced 11 fewer false drink items. It returned an empty drink list for the milk crate, tea cosy and empty wine rack. It still extracted coffee from the coffee table and lemonade from the enamel sign. Among the 25 multi-drink captions it got all drink names right on 16, up from 11.

The paired gain in drink precision was 13.5 percentage points (approximate 95% interval +2.4 to +24.1 points). For Gemma 4's measured 74.7% precision, the interval was 66.0%–83.0%. These are percentile intervals from 10,000 paired caption resamples within the four reference groups, seed 42. This comparison uses one balanced synthetic set.

Latency was measured for individual captions on a single DGX Spark GB10, in BF16 with the locked Transformers stack. Each model ran separately in dataset order after three unscored warm-up requests. Wall-clock timing spanned prompt tokenization through decoded assistant text with CUDA synchronized at both boundaries. Loading the model was outside the timing interval. Another process was resident on the GPU during the benchmark.

| Model | Median per caption | 95th percentile | Total for 128 |
|---|---:|---:|---:|
| Tuned Gemma 3 270M | 0.180 s | 0.281 s | 23.9 s |
| Stock Gemma 4 E2B IT | 1.429 s | 2.136 s | 184.1 s |

An earlier 270M timing pass that overlapped the model download had a median of 0.402 s. The table uses the two runs made with the same chat decoding code. The 270M replies matched all 128 previously recorded outputs exactly. Per-caption wall times in milliseconds are stored alongside the [paired assistant replies](foodextract-eval-128-predictions.jsonl).

### Gemma 4 A4B MoE versus E2B at Q8

We ran the instruction-tuned A4B and E2B GGUFs on the same DGX Spark using the CUDA build of llama.cpp at `74bca3950054eed1795f525cb9cf06bfe796492d`. Both used Q8_0 weights, full GPU layer offload, flash attention, a 2,048-token context, and one request at a time. The Spark already held the 26.86 GB A4B file. The comparison used the 5.05 GB E2B Q8_0 file. [A4B checkpoint revision](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/033f1ad73e950e049fd521ae599b3e5573a1517d) · [E2B checkpoint revision](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2)

The client sent the existing extraction prompt through each model's chat template to a temporary loopback server. Thinking was disabled. Requests used temperature zero, a 256-token output cap, and `cache_prompt=false`. Three warm-ups preceded the 128 measured captions in dataset order. Wall-clock time includes the local request and the full decoded reply and excludes model loading. Decode throughput pools generated tokens and server-reported decode time across the run. A separate GPU workload was present during the experiment.

| Q8_0 model | Drink precision | Drink recall | Both lists exact | Drink predicted on drink-free captions | Median latency | p95 latency | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B IT | 74/99 (74.7%) | 74/93 (79.6%) | 89/128 | 12/64 | 1.073 s | 1.603 s | 21.3 |
| Gemma 4 26B A4B IT | 88/98 (89.8%) | 88/93 (94.6%) | 116/128 | 4/64 | 1.570 s | 2.163 s | 16.0 |

A4B took 0.50 s longer per caption at the median and got 27 more captions entirely right. The full runs took 135.6 s for E2B and 201.4 s for A4B. A4B generated 2,375 output tokens versus 2,432 for E2B. The inference server reported zero cached prompt tokens for every scored request, and both models produced valid replies for all 128 captions.

A4B correctly left drinks empty for the coffee table and the lemonade sign. It still reported water for an empty water bottle and coffee for a stain. All five missed reference drink items were near-matches under strict string scoring, including `can of tonic water` for `tonic water` and `agua fresca` for `watermelon agua fresca`. A4B also recovered 108/111 food items with 114 food predictions, compared with E2B's 108/111 with 132 predictions. [Paired replies, wall times and server token timings](foodextract-eval-128-predictions.jsonl)

The A4B package contained an older chat template. With thinking off, llama.cpp appended a closed, empty thought channel to its generation prompt. The E2B prompt ended at the model-turn marker. Neither model returned reasoning content. Each file can be served with the following settings, using its own GGUF path.

```sh
llama-server -m "$weights" --host 127.0.0.1 --port 8088 -ngl 999 \
  --fit off --load-mode dio --flash-attn on -c 2048 -np 1 --cache-ram 0 \
  --jinja --reasoning off --temp 0
```

### Checking for overfitting

We scored step 228 on 142 captions it had trained on, using the same greedy generation and parser as on validation. The diagnostic sample draws from the original FoodExtract training split. It has the same numbers of food-only, drink-only, mixed and empty references as validation (44, 5, 16 and 77). Within each group we matched approximately on word count and number of labeled items, without reusing captions. The training sample contained 479 food and 31 drink items versus 475 and 30 on validation. Its source mix differed slightly (81 captions marked real versus 72 on validation).

| Step 228 | Matched sample from training | FoodExtract validation |
|---|---:|---:|
| Both lists exact, all captions | 119/142 (83.8%) | 87/142 (61.3%) |
| Both lists exact, nonempty references | 43/65 (66.2%) | 12/65 (18.5%) |
| Drink precision | 22/25 (88.0%) | 17/21 (81.0%) |
| Drink recall | 22/31 (71.0%) | 17/30 (56.7%) |

On the same 65 nonempty training captions, the starting checkpoint got both lists right on 21 and the final checkpoint on 43. On the 65 nonempty validation captions the count rose from 10 to 12. The [matched training sample and replies](overfit-training-sample.jsonl) can be passed directly to the scorer.

```sh
just score --validate --examples reports/overfit-training-sample.jsonl checkpoints/gemma-paired/checkpoint-228
just score --validate checkpoints/gemma-paired/checkpoint-228
```

Across the two continuation epochs, the arithmetic mean of logged training losses fell from 0.0618 to 0.0325, while teacher-forced validation loss rose slightly from 0.1641 to 0.1690. Generated drink precision and recall both improved over the same interval. The generalization gap is particularly large for complete extractions of nonempty captions.

FoodExtract marks 72 validation rows as `real` and 70 as `syn`. On the real subset, the starting and final checkpoints both recovered 5 of 10 drinks with 6 predictions. On the synthetic subset, they went from 9/24 to 12/15 correct predictions against 20 labeled drinks. The aggregate drink improvement was concentrated in synthetic captions. A caption-level bootstrap of the 142 validation rows (10,000 resamples, seed 42) gave an approximate 95% interval of 58%–96% for final drink precision. This interval describes sampling variability on the development split and does not account for checkpoint selection.

```sh
just train --continue-with-pairs checkpoints/sdpa-synthetic/checkpoint-249
just run checkpoints/gemma-paired/checkpoint-228 "A bowl of ramen and a glass of lemonade."
just score --validate checkpoints/gemma-paired/checkpoint-228
just score --validate --examples datasets/drinks-check.jsonl checkpoints/gemma-paired/checkpoint-228
```

## Adding drink examples to Gemma

Both experiments start from the pinned Gemma 3 270M IT weights. Each uses the same 1,278 FoodExtract training captions, 48 existing synthetic captions, 16 new served-drink captions, and 16 examples specific to the arm. The positive arm uses another 16 served drinks. The contrast arm uses 16 paired captions in which the beverage name appears as an ingredient, a condiment or on an empty container. Each arm trains for three epochs and 255 optimizer updates. The baseline used the original 48 synthetic examples and ran for 249 updates.

| Final Gemma checkpoint | Correct / predicted drinks | Precision | Recall (of 30) | Food-only captions with a predicted drink (of 44) | Empty captions with a predicted drink (of 77) | Both lists exact (of 142) | Malformed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 48 synthetic | 14 / 30 | 46.7% | 46.7% | 8 | 0 | 84 | 3 |
| +32 drink-positive | 10 / 17 | 58.8% | 33.3% | 1 | 0 | 87 | 6 |
| +16 served, +16 contrasts | 5 / 11 | 45.5% | 16.7% | 0 | 0 | 84 | 4 |

The drink-positive supplement produced 9 fewer false drink items and 4 fewer correct items than the baseline. The contrast arm eliminated drink predictions on all 44 food-only captions but recovered just 5 drinks. Some FoodExtract training labels count ingredients as drinks, including a jam label listing gin and lemon juice. The synthetic rule that distinguishes a served drink from an ingredient can conflict with the benchmark.

Requiring every predicted drink to appear as a complete phrase in the source caption raised the positive arm to 10/15 (66.7% precision). Requiring both new checkpoints to agree on a source phrase yielded 4/5 (80.0% precision, 13.3% recall).

## Using a span classifier for drinks

Of 1,278 FoodExtract training captions, 164 contained labeled drinks. A case-insensitive substring check found 243 of the 246 drink items in the corresponding caption. That makes copying a span from the input a plausible strategy. The optional classifier labels tokens as outside, beginning or inside a drink mention. Gemma still produces the food list.

| Drink decision on a well-formed Gemma reply | Correct / predicted drinks | Precision | Recall (of 30) | Food-only captions with a predicted drink | Empty captions with a predicted drink | Both lists exact |
|---|---:|---:|---:|---:|---:|---:|
| Accept high-confidence spans | 16 / 20 | 80.0% | 53.3% | 0 / 44 | 0 / 77 | 84 / 142 |
| Also accept a proposed span when Gemma names it | 18 / 23 | 78.3% | 60.0% | 1 / 44 | 0 / 77 | 85 / 142 |

The runnable configuration uses the second rule. Agreement recovered two additional correct drinks and introduced one additional false item. There were 5 false drink items overall and 12 missed reference drinks. The 77 empty captions had zero predicted drinks, though Gemma returned food on 3 of them. All configurations in this table retain the original Gemma food line and the same 3 malformed replies.

The encoder started from `FacebookAI/roberta-base` revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Of the 1,278 original training captions, 968 were used for fitting and 310 were reserved for calibration by caption hash. All 96 local synthetic captions went into fitting. After each epoch, we scored all observed span-confidence thresholds on calibration. Among options with at least 80% precision and 10 predictions, we chose the one recovering the most drinks. Epoch 2 reached 29/36 correct predictions on the 63 calibration drink items at a cutoff of 0.987515. The saved config contains the full-precision cutoff. Calibration evaluates the span classifier alone. The additional agreement rule uses the drink list generated by the original Gemma checkpoint at step 249.

An earlier span-only run using only FoodExtract fitting data and a coarse cutoff grid predicted two drinks on validation, both correct. The revised run added synthetic examples, rejected partial words and searched the observed calibration cutoffs. Their individual contributions have not been isolated.

## Evaluation

All systems use the same 142 captions from FoodExtract revision `444b184ce8ae14735f2b8043359f87ddb4b8e3ef` (10% holdout, seed 1). None is an exact duplicate of a FoodExtract training caption after case and whitespace normalization. The references contain 30 drink items across 21 captions. Exact item comparison ignores case, whitespace differences, duplicates and ordering. Malformed replies count as misses and contribute zero predicted items. This validation split has been used throughout model development. Performance on an independent test set is unknown.

```sh
just score --validate checkpoints/sdpa-synthetic/checkpoint-249
just score --validate checkpoints/sdpa-drinks-positive/checkpoint-255
just score --validate checkpoints/sdpa-drinks-contrast/checkpoint-255
uv run python train_drinks.py checkpoints/roberta-drinks-synthetic --with-synthetic
just score --validate checkpoints/sdpa-synthetic/checkpoint-249 \
  --drink-extractor checkpoints/roberta-drinks-synthetic
```

The [paired predictions](drink-precision-predictions.jsonl) contain each original validation row in order with its reference and the replies from the baseline, both synthetic arms, both continued Gemma checkpoints and the two-model pipeline.

| Weights | SHA-256 of model.safetensors |
|---|---|
| sdpa-synthetic/checkpoint-249 | `cb98e44169e01d66333fa206043a912f02b6139b5eed13acb68e764e250ba6b9` |
| gemma-paired/checkpoint-228 | `38265358511a1e7766cf748ffbba45ee2e8991373b486fac287cce5649a12ec3` |
| sdpa-drinks-contrast/checkpoint-255 | `f71f0596f5119c6047c44a3e15c1b73393b79f9722b7431c889bbdd2895cea50` |
| sdpa-drinks-positive/checkpoint-255 | `1087e8be6cd2c4165690d9b0136971833f4c8b414e4c03bab49e28052ab5b79b` |
| roberta-drinks-synthetic | `f55f97748a6e3e66a52fb1d0f9d5c86dafdecfb11b903f1456eef9af390a6250` |
