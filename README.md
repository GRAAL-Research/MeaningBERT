<div align="center">

[![Formatting](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/formatting.yml/badge.svg?branch=main)](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/formatting.yml)
[![Linting](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/linting.yml/badge.svg?branch=main)](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/linting.yml)
[![Tests](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/GRAAL-Research/MeaningBERT/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/GRAAL-Research/MeaningBERT/branch/main/graph/badge.svg)](https://codecov.io/gh/GRAAL-Research/MeaningBERT)

[![pr welcome](https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?)](https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

[![Dataset Download](https://img.shields.io/badge/Download%20Dataset-blue?style=for-the-badge&logo=download)](https://github.com/GRAAL-Research/csmd)

</div>

# MeaningBERT

MeaningBERT is an automatic, trainable metric of meaning preservation between two sentences. This repository holds three
generations of it. They share a name and a codebase but answer different questions, so each has its own section, its own
paper or report, and its own artifacts. Start with the table below.

## Three generations, three questions

| | Question | Output | Paper | Weights | Section |
|---|---|---|---|---|---|
| **v1** | How much meaning do two sentences share? | 0 to 100 | [MeaningBERT: assessing meaning preservation between sentences](https://www.frontiersin.org/articles/10.3389/frai.2023.1223924/full) (Frontiers in AI, 2023) | [`davebulaval/MeaningBERT`](https://huggingface.co/davebulaval/MeaningBERT), repository root | [v1 and v2](#v1-and-v2-the-unsigned-metric) |
| **v2** | Same question, on a corpus ten times larger and a bounded head | 0 to 100 | none (measurements in this README) | same repository, subfolders `large` and `base`<sup>†</sup> | [v1 and v2](#v1-and-v2-the-unsigned-metric) |
| **v3** | Do they share meaning, **and does the second sentence say the opposite?** | **-100 to 100** | *Unrelated Is Not Opposed: A Signed Scale for Meaning Preservation* ([`paper/v3`](paper/v3)) | a polarity head, composed with a v2 checkpoint | [v3](#v3-the-signed-scale) |

<sup>†</sup> `base` is measured but not published, see [Which checkpoint to load](#which-checkpoint-to-load).

The v3 scale does not replace v2. It **composes** a v2 checkpoint (how close) with a separate polarity head (same or
opposite), and neither is retrained for the composition.

## Where each artifact lives

| Artifact | v1 | v2 | v3 |
|---|---|---|---|
| Paper source | the Frontiers article (not in this repository) | none | [`paper/v3/`](paper/v3): `main.tex`, tables and figures |
| Code that builds the data | `src/training/prepare_datasets.py` | `src/data/` (loaders, merge, split) | `src/data/` (`build_polarity_corpus.py`, `build_lexical_augmentation.py`, `loaders/`) |
| Code that trains | `src/training/few_shot_training.py` | `src/training/`, same entry point | `src/training/train_polarity.py` (one polarity head per seed) |
| Code that measures | `src/figures_generator/analyze_sweep_results.py` | `src/diagnostics/` (sanity, symmetry), `src/figures_generator/analyze_v2_experiment.py` | `src/diagnostics/composition.py`, `minimal_pairs.py`, `cross_task.py`, `dissociation.py`, `signed_on_simplification.py`; `src/figures_generator/analyse_v3.py` |
| Scorer for users | `transformers` directly | `src/meaningbert/scorer.py` (`MeaningBERTScorer`) | `compose` in `src/diagnostics/composition.py` |
| Results | `results/sweep_summary.csv`, `results/RESULTATS.md` | `results/v2-runs/`, `results/grid/` | [`results/v3/`](results/v3): one JSON per cell, every number of the paper |
| Corpora | CSMD, [`davebulaval/CSMD`](https://huggingface.co/datasets/davebulaval/CSMD) | merged magnitude corpus (rebuilt by the loaders) | polarity corpus, rebuilt by `build_polarity_corpus.py`; the built folders under `datastore/` are not versioned |
| Model weights | DVC pointer `datastore/V1.dvc` and the hub | `datastore/V2.dvc` and the hub | `datastore/V3.dvc`; polarity head (AUG+LEX, seed 42) at [`davebulaval/MeaningBERT-polarity`](https://huggingface.co/davebulaval/MeaningBERT-polarity), other seeds via `train_polarity.py` |
| Decision notes | none | `docs/H1-*`, `docs/H5-*`, `docs/H6-*`, `docs/corpus-*` | [`docs/v3-echelle-signee.md`](docs/v3-echelle-signee.md) |

`results/` at its root keeps the v1 and v2 summaries; everything produced for the v3 paper is under `results/v3/`, and the
tables of the paper are generated from it, never edited by hand (`paper/v3/table_*.tex` say so in their first line).

## v3: the signed scale

An unsigned metric scores "The price of gas rose this week" against "The price of gas fell this week" at 76.42 out of 100:
the two sentences share their topic and almost every word, and the metric reads that overlap as preserved meaning. v3 adds
the missing direction:

```
signed score = magnitude x (1 - 2 x p_contradiction)
```

with `magnitude` in `[0, 100]` from a v2 checkpoint and `p_contradiction` in `[0, 1]` from a **polarity head**, a
three-class classifier (entailment, neutral, contradiction) fine-tuned on a stratified, leakage-controlled inference
corpus. Identical pairs keep their score, unrelated pairs score 0 whatever their polarity (a product, not a subtraction),
and a contradiction lands below zero.

```python
# PYTHONPATH=src
import numpy as np
from diagnostics.composition import compose

magnitude = np.array([76.42])  # from MeaningBERT (v2 `large`)
p_contradiction = np.array([0.99])  # from a polarity head
print(compose(magnitude, p_contradiction))  # negative: the pair is a contradiction
```

### Reproduce the v3 results

Every command runs from the repository root. The numbers of the paper are the files of `results/v3/`; the steps below
regenerate them.

```bash
# 1. Corpus: merge the inference corpora, probes held out, then the lexical augmentation.
PYTHONPATH=src python src/data/build_polarity_corpus.py --out datastore/polarity
PYTHONPATH=src python src/data/build_lexical_augmentation.py \
    --corpus datastore/polarity/corpus --out datastore/polarity/corpus-lex

# 2. Polarity heads: one per seed (the paper uses ten, 42 to 51).
PYTHONPATH=src python src/training/train_polarity.py \
    --corpus datastore/polarity --checkpoint microsoft/deberta-v3-large --seed 42

# 3. Compose with a v2 checkpoint and score on SICK.
PYTHONPATH=src python src/diagnostics/composition.py \
    --magnitude davebulaval/MeaningBERT --magnitude-subfolder large \
    --polarity results/polarity/<head>/seed42/model

# 4. One-word edits, the sanity suites and the tables.
PYTHONPATH=src python src/diagnostics/minimal_pairs.py build --out results/v3/minimal-pairs.json
PYTHONPATH=src python src/figures_generator/analyse_v3.py --results results/v3
PYTHONPATH=src python src/figures_generator/matched_retention.py
```

The full grid is roughly 500 GPU-hours (see the appendix of the paper); a single head trains in about two hours on one
modern GPU. `src/diagnostics/releve_corpus_v3.py` audits the corpora before anything trains.

## v1 and v2: the unsigned metric

MeaningBERT v1 was proposed in
[MeaningBERT: assessing meaning preservation between sentences](https://www.frontiersin.org/articles/10.3389/frai.2023.1223924/full).
It assesses meaning preservation between two sentences, correlates highly with human judgments, and passes sanity checks.

> This public version of our model uses the best model trained (where in our article, we present the performance results
> of an average of 10 models) for a more extended period (500 epochs instead of 250). We have observed later that the
> model can further reduce dev loss and increase performance. Also, we have changed the data augmentation technique used
> in the article for a more robust one, that also includes the commutative property of the meaning function. Namely, 
> Meaning(Sent_a, Sent_b) = Meaning(Sent_b, Sent_a).

- [HuggingFace Model Card](https://huggingface.co/davebulaval/MeaningBERT)
- [HuggingFace Metric Card](https://huggingface.co/spaces/davebulaval/meaningbert)

## Sanity Check

Correlation to human judgment is one way to evaluate the quality of a meaning preservation metric.
However, it is inherently subjective, since it uses human judgment as a gold standard, and expensive since it requires
a large dataset annotated by several humans. As an alternative, we designed three automated tests: evaluating meaning
preservation between identical sentences (which should be 100% preserving), between unrelated sentences (which should be
0% preserving), and between the same pair given in both orders (which should return the same score twice).
In these tests, the meaning preservation target value is not subjective and does not require human annotation to
be measured. They represent a trivial and minimal threshold a good automatic meaning preservation metric should be able to
achieve. Namely, a metric should be minimally able to return a perfect score (i.e., 100%) if two identical sentences are
compared and return a null score (i.e., 0%) if two sentences are completely unrelated.

### Identical Sentences

The first test evaluates meaning preservation between identical sentences. To analyze the metrics' capabilities to pass
this test, we count the number of times a metric rating was greater or equal to a threshold value X∈[95, 99] and divide
It is calculated by the number of sentences to create a ratio of the number of times the metric gives the expected rating. To account
for computer floating-point inaccuracy, we round the ratings to the nearest integer and do not use a threshold value of
100%.

### Unrelated Sentences

Our second test evaluates meaning preservation between a source sentence and an unrelated sentence generated by a large
language model.3 The idea is to verify that the metric finds a meaning preservation rating of 0 when given a completely
irrelevant sentence mainly composed of irrelevant words (also known as word soup). Since this test's expected rating is
0, we check that the metric rating is lower or equal to a threshold value X∈[5, 1].
Again, to account for computer floating-point inaccuracy, we round the ratings to the nearest integer and do not use
a threshold value of 0%.

### Symmetry

Our third test evaluates a property of the metric rather than of a sentence pair. `meaning(A, B)` and `meaning(B, A)`
ask the same question, how much of the meaning is shared, and the position of a sentence in the call carries no semantic
information. The two calls should therefore return the same number. Unlike the two tests above, this one needs no
generated data at all: it re-scores the evaluation pairs in the reverse order and measures the absolute difference,
which has an expected value of exactly 0.

A metric can pass the first two tests and fail this one. It is worth measuring because the failure is silent: two
studies using the same metric, one calling `meaning(source, simplification)` and the other `meaning(simplification,
source)`, would report different numbers with nothing signalling the discrepancy.

Measured on 1652 test pairs, mean absolute difference between the two orders:

| model | mean | median | pairs differing by more than 10 points |
|---|---|---|---|
| MeaningBERT v1, as published | 6.12 | 3.12 | **20.8 %** |
| v2 trained without mirrored pairs | 7.79 | 4.88 | 31.1 % |
| **v2 as released** | **1.48** | **0.74** | **0.6 %** |

The property is taught, not enforced: the training corpus contains the mirror of every non-identical pair, with the
label carried over unchanged. That brings the violation down by a factor of five, and it does not remove it. The scorer
deliberately runs a single direction, the one you pass, rather than averaging both: averaging would make the property
exact at twice the inference cost, and would hide in the wrapper a residual violation that belongs in the results. Pass
your pairs in a consistent order.

## MeaningBERT v2: which checkpoint to use

Two checkpoints, trained on the same v2 corpus with the same recipe and differing only in
their encoder. **`large` is published; `base` is measured but not published yet**, which is
why its column carries a single seed. Every number below is measured on the same held-out
test set of 1536 human-annotated pairs, with the control pairs reported separately rather
than folded into the correlation.

| | **`large`** | **`base`** |
|---|---|---|
| encoder | `deberta-v3-large` | `bert-base-uncased` |
| parameters | 435 M | 110 M |
| Pearson *r* | **0.704 ± 0.009** (10 seeds) | 0.637 (1 seed) |
| RMSE | 18.20 ± 0.56 | 20.23 |
| identical pairs scored above 95 | **97.1 % ± 1.4** | 70.4 % |
| unrelated pairs scored below 5 | **99.2 % ± 0.4** | 97.2 % |
| 100 pairs, GPU | 1.16 s | **0.36 s** |
| 100 pairs, CPU | 9.49 s | **1.99 s** |
| weights | 1740 MB | **438 MB** |
| peak VRAM | 2181 MB | **514 MB** |

### The delta, and what it costs

The large encoder buys **+0.067 Pearson** and, more importantly, **+26.7 points on the
identical-pair check**. It costs 3.2 times the inference time on GPU, 4.8 times on CPU,
and 4 times the memory.

The correlation gap is the smaller half of the story. `bert-base-uncased` scores a sentence
against *itself* below 95 almost a third of the time, which is a failure mode a user meets
on real input, not a second-decimal difference on a benchmark. If a wrong score on an
identical pair matters for your use, the gap is not 0.067, it is disqualifying.

Two caveats travel with `base`. It was trained on **one seed** where `large` has ten, so its
numbers carry no spread and may move by the ±0.016 seen elsewhere. And on GPU it is not
meaningfully faster than the third model below.

### A third model, measured but not shipped

This one is **not released**, and is reported because it changes how the two published
checkpoints should be read.

`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, fine-tuned on the same v2 corpus, reaches
**0.679 ± 0.008** over 9 seeds with sanity checks statistically indistinguishable from the
large model. It runs at **0.37 s per 100 pairs on GPU**, which is the same speed as
`bert-base-uncased` (0.36 s), and 2.84 s on CPU against 1.99 s.

So on a GPU there is no speed argument for a BERT encoder: an NLI-pretrained base model is
as fast, correlates 0.042 higher, and passes the sanity checks. `base` earns its place on
CPU, where it is 1.4 times faster, and there only if the identical-pair failures are
acceptable for the use.

The practical reading: at constant size, what the encoder was pretrained on matters more
than which encoder it is. That is also why most of the v2 gain comes from the corpus rather
than from scaling the model.

### Where the gain comes from

Measured on the same test set, at constant recipe:

| | Pearson |
|---|---|
| v1 as published: `bert-base` + v1 corpus + linear head | 0.323 |
| `bert-base` + **v2 corpus** + clamped head + augmentation | 0.637 |
| `deberta-v3-large`, same recipe | 0.704 |

The corpus and the training recipe account for **+0.314**; the larger encoder adds
**+0.067**. Scaling the model is the small lever here.

### One property the metric does not guarantee

See [Symmetry](#symmetry) above: the released model differs by 1.48 points on average between the two argument orders,
against 6.12 for the published v1 model. The scorer runs one direction, the one you pass.

## Use MeaningBERT

You can use MeaningBERT as a [model](https://huggingface.co/davebulaval/MeaningBERT) that you can retrain or use for
inference using the following with HuggingFace

```python
# Load model directly. subfolder="large" is the v2 checkpoint; without it you get v1.
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("davebulaval/MeaningBERT", subfolder="large")
model = AutoModelForSequenceClassification.from_pretrained("davebulaval/MeaningBERT", subfolder="large")
```

or you can use MeaningBERT as a metric for evaluation (no retrain) using the following with HuggingFace

```python
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("davebulaval/MeaningBERT", subfolder="large")
scorer = AutoModelForSequenceClassification.from_pretrained("davebulaval/MeaningBERT", subfolder="large")
scorer.eval()

documents = ["He wanted to make them pay.", "This sandwich looks delicious.", "He wants to eat."]
simplifications = ["He wanted to make them pay.", "This sandwich looks delicious.",
                   "Whatever, whenever, this is a sentence."]

# We tokenize the text as a pair and return Pytorch Tensors.
# max_length is explicit on purpose: deberta-v3-large declares no maximum length, so
# truncation=True alone silently does nothing and a long pair reaches the model whole.
# 256 is the bound the v2 checkpoints were trained under.
tokenize_text = tokenizer(documents, simplifications, truncation=True, max_length=256,
                          padding=True, return_tensors="pt")

with torch.no_grad():
    # We process the text
    scores = scorer(**tokenize_text)

# The output head is applied OUTSIDE the model, so the logits are NOT the score.
# config.meaningbert_output_head says which one: "clamped" for the v2 checkpoints.
print((scores.logits.squeeze(-1).clamp(0, 1) * 100).tolist())
```

> **The v1 snippet does not carry over.** v1 was trained with a linear head whose logit *is* the score, so its model card
> prints `scores.logits.tolist()` directly. The v2 checkpoints apply a bounded head outside the model: printing the raw
> logits returns unit-scale values such as `0.83`, silently, with no error. Read `config.meaningbert_output_head` and map
> accordingly, or use `meaningbert.scorer.MeaningBERTScorer`, which reads it for you and always returns 0-100.

```python
# The same thing, without having to know which head the checkpoint uses
from meaningbert import MeaningBERTScorer

scorer = MeaningBERTScorer("davebulaval/MeaningBERT", subfolder="large")
print(scorer.score(documents, simplifications))
```
or using our HuggingFace Metric module

```python
import evaluate

documents = ["He wanted to make them pay.", "This sandwich looks delicious.", "He wants to eat."]
simplifications = ["He wanted to make them pay.", "This sandwich looks delicious.",
                   "Whatever, whenever, this is a sentence."]

# Three checkpoints, named as the second argument of evaluate.load.
# "large" is the default: deberta-v3-large, the recommended one.
meaning_bert = evaluate.load("davebulaval/meaningbert")
meaning_bert = evaluate.load("davebulaval/meaningbert", "large")  # the same thing

# "base" is bert-base-uncased: 3.2x faster on GPU, 4.8x on CPU, a quarter of the memory.
meaning_bert_base = evaluate.load("davebulaval/meaningbert", "base")

# "v1" is the model published with the 2023 article, unchanged.
meaning_bert_v1 = evaluate.load("davebulaval/meaningbert", "v1")

print(meaning_bert.compute(references=documents, predictions=simplifications))
```

### Which checkpoint to load

The two v2 checkpoints are **subfolders of the same repository**,
[davebulaval/MeaningBERT](https://huggingface.co/davebulaval/MeaningBERT), whose root is still the v1 model. Nothing
already loading that repository changes behaviour.

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("davebulaval/MeaningBERT", subfolder="large")
```

| name | encoder | Pearson *r* | identical pairs above 95 | 100 pairs, GPU / CPU | weights |
|---|---|---|---|---|---|
| **`large`** (default) | `deberta-v3-large` | **0.704 ± 0.009** | **97.1 % ± 1.4** | 1.16 s / 9.49 s | 1740 MB |
| `base`<sup>†</sup> | `bert-base-uncased` | 0.637 | 70.4 % | **0.36 s / 1.99 s** | **438 MB** |
| `v1` | `bert-base-uncased` | 0.323 | 0 % | 0.36 s / 1.99 s | 438 MB |

<sup>†</sup> `base` is **not published yet**: its figures come from a single seed, against ten for `large`, and loading it
raises rather than falling back on another checkpoint. A name that does not exist raises too, so a typo cannot silently
swap the model under you.

Load `base` when you score at volume or have no GPU, `large` when a wrong score costs you something. On a GPU the speed
argument is weak, see [A middle option worth knowing about](#a-middle-option-worth-knowing-about).

The numbers are detailed in [MeaningBERT v2: which checkpoint to use](#meaningbert-v2-which-checkpoint-to-use).


------------------

## Cite

Use the following citation to cite MeaningBERT

```
@ARTICLE{10.3389/frai.2023.1223924,
AUTHOR={Beauchemin, David and Saggion, Horacio and Khoury, Richard},    
TITLE={MeaningBERT: assessing meaning preservation between sentences},      
JOURNAL={Frontiers in Artificial Intelligence},      
VOLUME={6},           
YEAR={2023},      
URL={https://www.frontiersin.org/articles/10.3389/frai.2023.1223924},       
DOI={10.3389/frai.2023.1223924},      
ISSN={2624-8212},   
}
```

------------------

## Contributing to MeaningBERT

We welcome user input, whether it regards bugs found in the library or feature propositions! Make sure to have a
look at our [contributing guidelines](https://github.com/GRAAL-Research/MeaningBERT/blob/main/.github/CONTRIBUTING.md)
for more details on this matter.

## License

MeaningBERT is MIT licensed, as found in
the [LICENSE file](https://github.com/GRAAL-Research/MeaningBERT/blob/main/LICENSE).

------------------


