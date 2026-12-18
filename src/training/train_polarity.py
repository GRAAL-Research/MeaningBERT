"""Train the v3 polarity head: three classes, on its own, before it composes anything.

Experiment 3 of ``docs/v3-echelle-signee.md``. The question it answers is narrow on
purpose: **does a polarity classifier work at all on this corpus**, measured as a
classifier, before anyone multiplies its output by a magnitude and calls the product a
signed score. A composition built on a head that cannot tell a contradiction from a
paraphrase would fail in a way no end-to-end number explains.

Why a separate script rather than a flag on ``few_shot_training.py``. That script is 761
lines built around a regression target with a bounded output head, a 0-100 rescaling and
sanity checks defined on that scale. None of it applies to a three-class classifier, and
threading a second mode through it would put the v2 pipeline at risk for no gain.

What it reports, beyond accuracy:

- **the confusion matrix**, because the errors that matter are not symmetric. Calling a
  contradiction "neutral" costs the sign; calling a neutral pair a contradiction invents
  one. Accuracy hides which is happening.
- **the two held-out probes**, MoNLI and NaN-NLI, which never appear in training. They
  are where the corpus cannot help: minimal pairs under negation. A head that scores well
  on VitaminC and at chance on NaN-NLI has learned the corpus, not the relation.

Run::

    PYTHONPATH=src python src/training/train_polarity.py \\
        --corpus datastore/polarity --checkpoint microsoft/deberta-v3-large --seed 42
"""

from __future__ import annotations

import json
import math
import os
import shutil
from typing import Any, Final, Optional

import click
import numpy as np

from data.schema import POLARITY_CLASSES

#: Class index to name, for reports. Inverted once here rather than in five places.
CLASS_NAMES: Final[tuple[str, ...]] = tuple(
    name for name, _ in sorted(POLARITY_CLASSES.items(), key=lambda item: item[1])
)

#: Use the development split whole. It is built stratified by class and by corpus, and at
#: about twelve thousand rows it is cheap enough to score after every epoch. Sampling it
#: here would undo that stratification at random, which is worse than the cost it saves;
#: the option survives only for a corpus built without ``--eval-per-class``.
DEFAULT_DEV_SAMPLE: Final[int] = 0


def confusion(predictions: np.ndarray, labels: np.ndarray) -> list[list[int]]:
    """Confusion matrix as ``matrix[true][predicted]``, in class-index order.

    Args:
        predictions: Predicted class indices.
        labels: True class indices.

    Returns:
        A ``k x k`` matrix of counts, with rows reading as "what the true class became".
    """
    size = len(CLASS_NAMES)
    matrix = [[0] * size for _ in range(size)]
    for true, predicted in zip(labels.astype(int), predictions.astype(int)):
        matrix[true][predicted] += 1
    return matrix


def per_class_f1(matrix: list[list[int]]) -> dict[str, float]:
    """F1 per class, from the confusion matrix.

    Macro-F1 is reported beside accuracy because the classes are not balanced in the
    evaluation splits: VitaminC's test set is 48 % entailment and 17 % neutral, so a head
    that never predicts neutral still scores respectably on accuracy alone.

    Args:
        matrix: Output of :func:`confusion`.

    Returns:
        One F1 per class name, plus ``macro``.
    """
    scores: dict[str, float] = {}
    for index, name in enumerate(CLASS_NAMES):
        true_positive = matrix[index][index]
        predicted = sum(row[index] for row in matrix)
        actual = sum(matrix[index])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        scores[name] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    scores["macro"] = sum(scores[name] for name in CLASS_NAMES) / len(CLASS_NAMES)
    return scores


class DivergenceError(RuntimeError):
    """Raised when training stops being a training run."""


#: How a sentence pair is written out for a tokenizer that has no pair template.
#: The labels are the ones the inference literature poses the task with, and the
#: newline is a token every byte-level vocabulary already has.
PAIR_TEMPLATE: Final = "premise: {first}\nhypothesis: {second}"


def needs_pair_template(tokenizer) -> bool:
    """Whether this tokenizer silently glues a sentence pair together.

    Encoder tokenizers carry a pair post-processor and produce
    ``[CLS] a [SEP] b [SEP]``, so the boundary is a token the model can attend to.
    Decoder-only tokenizers have none: ``tokenizer(a, b)`` returns the concatenation
    and nothing marks where the premise ends. SmolLM2 encoded the SICK pair
    ("A man is playing a guitar", "A man is playing an instrument") as
    ``"A man is playing a guitarA man is playing an instrument"``, and a model asked
    whether the second sentence denies the first cannot be told where the first ends.

    No checkpoint in the current registry needs this, since all seven are encoders.
    It stays because the failure is silent: the run converges, writes a plausible
    metrics.json and reports a low number that reads as a weak model. See
    docs/smollm2-ecarte.md.

    The separator token is the reliable signal: a tokenizer without one has no pair
    template, whatever its family.
    """
    return tokenizer.sep_token_id is None


def encode_pair(tokenizer, first: list[str], second: list[str]) -> tuple[list[str], Optional[list[str]]]:
    """Give the tokenizer a pair it can mark the boundary of.

    Returns the two arguments to pass to ``tokenizer(...)``: the pair unchanged when
    the tokenizer knows what to do with it, and a single templated string otherwise.
    """
    if not needs_pair_template(tokenizer):
        return first, second
    return [PAIR_TEMPLATE.format(first=a, second=b) for a, b in zip(first, second)], None


def divergent_log(logs: dict[str, Any] | None) -> str | None:
    """Name the field that stopped being finite in a Trainer log line, or None."""
    for key in ("loss", "grad_norm"):
        value = (logs or {}).get(key)
        if value is None:
            continue
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            continue
        if not finite:
            return f"{key} vaut {value}"
    return None


def degenerate(summary: dict[str, Any]) -> str | None:
    """Name the way a result is unusable, or None when it looks like learning.

    A cell that diverges still finishes, still writes predictions and still produces a
    macro-F1. That number is the majority-class floor and it is indistinguishable from a
    weak-but-real result unless someone opens the confusion matrix. Nine such cells were
    aggregated into a mean before anyone noticed, so the check belongs in the code.
    """
    matrix = summary["confusion"]
    used = [index for index, _ in enumerate(CLASS_NAMES) if any(row[index] for row in matrix)]
    if len(used) < 2:
        name = CLASS_NAMES[used[0]] if used else "aucune"
        return f"toutes les predictions tombent dans une seule classe ({name})"
    if not math.isfinite(summary["macro_f1"]):
        return "macro-F1 non fini"
    return None


def summarise(predictions: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class F1 and the confusion matrix, in one dict."""
    matrix = confusion(predictions, labels)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(CLASS_NAMES)))
    f1 = per_class_f1(matrix)
    return {
        "n": total,
        "accuracy": correct / total if total else float("nan"),
        "macro_f1": f1["macro"],
        "f1": {name: f1[name] for name in CLASS_NAMES},
        "confusion": matrix,
        "class_names": list(CLASS_NAMES),
    }


def compute_metrics(eval_prediction) -> dict[str, float]:
    """Trainer hook: accuracy and macro-F1, the two scalars it can track."""
    logits, labels = eval_prediction
    predictions = np.asarray(logits).argmax(axis=-1)
    got = summarise(predictions, np.asarray(labels))
    return {"accuracy": got["accuracy"], "macro_f1": got["macro_f1"]}


def align_padding(tokenizer, model) -> bool:
    """Give a decoder-only checkpoint the pad token a batched classifier needs.

    Encoders ship a pad token because masked language modelling needs one. Decoder-only
    checkpoints, SmolLM2 and the Llama family among them, do not: nothing in causal
    language modelling pads. A sequence classifier does, on every batch, and the failure
    is two-sided. The collator raises on a tokenizer with no pad token, and a model whose
    ``pad_token_id`` is unset pools over the padding as if it were text, which is silent.

    Reusing the end-of-sequence token is the usual remedy and is safe here because the
    attention mask already hides those positions from the encoder stack.

    Returns whether anything was changed, so a caller can say so in its log.
    """
    if tokenizer.pad_token_id is not None and model.config.pad_token_id is not None:
        return False
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("checkpoint has neither a pad token nor an end-of-sequence token")
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    return True


def head_reuse_plan(id2label: Optional[dict]) -> tuple[bool, Optional[list[int]]]:
    """Decide whether a checkpoint's existing classification head can be reused.

    Starting from a head already trained on natural language inference is close to free and
    directly on task, and the dissociation baseline says that is where polarity comes from.
    But the head is only reusable if its class ORDER is ours, and the order is not a
    convention anyone agreed on:

    * ``MoritzLaurer/DeBERTa-v3-*-mnli-*`` publishes ``{0: entailment, 1: neutral,
      2: contradiction}``, which is exactly ``POLARITY_CLASSES``;
    * ``roberta-large-mnli`` publishes ``{0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT}``,
      the reverse.

    Both have three labels, so ``ignore_mismatched_sizes`` sees no mismatch and keeps the
    head either way. On the reversed one that silently trains from a permuted head, which
    is the same failure mode as the swapped SICK encoding: it does not crash, it just
    makes every number slightly wrong for a reason nobody can see.

    Args:
        id2label: The checkpoint's mapping, or None.

    Returns:
        Whether the head is on our label space, and the permutation that puts the
        checkpoint's classes into our order, or None when no reuse is possible.

    Raises:
        ValueError: If the checkpoint carries three labels that are recognisably an
            inference label space but cannot be mapped onto ours. Guessing here is how a
            permuted head gets shipped.
    """
    if not id2label or len(id2label) != len(CLASS_NAMES):
        return False, None

    names = {index: str(label).strip().lower() for index, label in id2label.items()}
    if not set(names.values()) <= set(CLASS_NAMES):
        # Not an inference label space at all, e.g. LABEL_0 / LABEL_1. Nothing to reuse and
        # nothing to warn about.
        return False, None

    if len(set(names.values())) != len(CLASS_NAMES):
        raise ValueError(f"checkpoint label space {id2label} is not a permutation of {list(CLASS_NAMES)}")

    by_name = {label: index for index, label in names.items()}
    return True, [by_name[name] for name in CLASS_NAMES]


def output_layer(model: Any) -> Any:
    """Return the final linear layer of a sequence-classification head.

    The head is not the same object across families, and the difference is invisible until
    it raises. ``DebertaV2ForSequenceClassification.classifier`` IS the linear layer, so it
    carries ``weight`` directly. ``RobertaForSequenceClassification.classifier`` is a
    ``RobertaClassificationHead``, a dense layer plus a projection, and the logits come out
    of ``out_proj``. Reaching for ``classifier.weight`` on a RoBERTa model raises, and
    ``roberta-large-mnli`` is precisely the checkpoint that needs its rows permuted.

    Args:
        model: A loaded sequence-classification model.

    Returns:
        The module whose ``weight`` rows are the classes.

    Raises:
        AttributeError: If no linear layer can be found, rather than permuting something
            that is not the head.
    """
    head = model.classifier
    for candidate in (head, getattr(head, "out_proj", None)):
        if candidate is not None and hasattr(candidate, "weight") and candidate.weight.dim() == 2:
            return candidate
    raise AttributeError(f"no output linear layer found on {type(head).__name__}")


#: Corpus tags of the general NLI rows added against forgetting (replay rows, not part of the v3 release):
#: ``mnli`` in English, ``mnli-<lang>`` translated.
REPLAY_PREFIX: Final[str] = "mnli"


def distillation_mask(corpora: list[str], scope: str) -> list[float]:
    """Which training rows the distillation term applies to, as 0/1 weights.

    ``all`` is plain learning without forgetting (Li and Hoiem, 2017): every row is pulled
    towards the original model. ``replay`` restricts the pull to the general NLI rows,
    where the original model is a trustworthy teacher; on the lexical rows it is the very
    behaviour the training sets out to change.

    Args:
        corpora: The ``corpus`` column of the training split.
        scope: ``all`` or ``replay``.

    Returns:
        One weight per row.

    Raises:
        ValueError: On an unknown scope, or on ``replay`` over a corpus without replay rows,
            which would silently train without distillation.
    """
    if scope == "all":
        return [1.0] * len(corpora)
    if scope != "replay":
        raise ValueError(f"unknown distillation scope: {scope}")
    mask = [1.0 if corpus.startswith(REPLAY_PREFIX) else 0.0 for corpus in corpora]
    if not any(mask):
        raise ValueError("distillation scope 'replay' on a corpus without replay rows")
    return mask


def distillation_loss(student: Any, teacher: Any, temperature: float, mask: Any = None) -> Any:
    """Temperature-scaled KL(teacher || student), averaged over the masked rows.

    Scaled by ``temperature ** 2`` so its gradient keeps the magnitude of the cross-entropy
    whatever the temperature (Hinton et al., 2015).

    Args:
        student: Student logits, ``(batch, classes)``.
        teacher: Teacher logits, same shape, without gradient.
        temperature: Softening temperature, above zero.
        mask: Optional per-row weights, ``(batch,)``.

    Returns:
        A scalar tensor; zero when the mask selects no row.
    """
    import torch.nn.functional as F  # pylint: disable=import-outside-toplevel

    log_student = F.log_softmax(student / temperature, dim=-1)
    log_teacher = F.log_softmax(teacher / temperature, dim=-1)
    per_row = (log_teacher.exp() * (log_teacher - log_student)).sum(dim=-1) * temperature**2
    if mask is None:
        return per_row.mean()
    mask = mask.to(per_row.dtype)
    return (per_row * mask).sum() / mask.sum().clamp(min=1.0)


def freeze_bottom(model: Any, layers: int) -> int:
    """Freeze the embeddings and the *layers* lowest encoder layers; return the count frozen.

    The partial fine-tuning arm of the forgetting study: the lexical lesson is learned in
    the top of the encoder while the bottom keeps the representation the off-the-shelf
    head was trained on.

    Raises:
        ValueError: If the encoder has fewer layers than asked, or no ``encoder.layer``.
    """
    base = getattr(model, model.base_model_prefix)
    stack = getattr(getattr(base, "encoder", None), "layer", None)
    if stack is None:
        raise ValueError(f"no encoder.layer on {type(base).__name__}")
    if layers > len(stack):
        raise ValueError(f"asked to freeze {layers} layers of {len(stack)}")
    for module in [base.embeddings, *stack[:layers]]:
        for parameter in module.parameters():
            parameter.requires_grad = False
    return layers


@click.command()
@click.option("--corpus", required=True, help="Directory produced by build_polarity_corpus.py.")
@click.option("--checkpoint", default="microsoft/deberta-v3-large", show_default=True)
@click.option("--output-dir", required=True)
@click.option("--seed", default=42, show_default=True)
@click.option("--epochs", default=2.0, show_default=True)
@click.option("--lr", default=1e-5, show_default=True)
@click.option("--batch-size", default=16, show_default=True)
@click.option("--grad-accum", default=2, show_default=True)
@click.option("--max-length", default=256, show_default=True)
@click.option("--dev-sample", default=DEFAULT_DEV_SAMPLE, show_default=True, help="0 to use the whole dev split.")
@click.option("--keep-model/--no-keep-model", default=True, show_default=True)
@click.option(
    "--bf16/--no-bf16",
    default=False,
    show_default=True,
    help="Only on compute 8.0 or better. Off by default so a Pascal run stays bit-comparable.",
)
@click.option("--distill-weight", default=0.0, show_default=True, help="KL towards the original model; 0 is off.")
@click.option("--distill-temperature", default=2.0, show_default=True)
@click.option("--distill-scope", type=click.Choice(["all", "replay"]), default="all", show_default=True)
@click.option("--freeze-layers", default=0, show_default=True, help="Freeze embeddings and this many lowest layers.")
def main(  # noqa: PLR0913 # pylint: disable=too-many-arguments,too-many-positional-arguments
    corpus: str,
    checkpoint: str,
    output_dir: str,
    seed: int,
    epochs: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    dev_sample: int,
    keep_model: bool,
    bf16: bool,
    distill_weight: float,
    distill_temperature: float,
    distill_scope: str,
    freeze_layers: int,
) -> None:
    """Train one polarity head and write its metrics, including the held-out probes."""
    import torch
    from datasets import load_from_disk
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    splits = load_from_disk(f"{corpus}/corpus")
    probes = load_from_disk(f"{corpus}/probes")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def prepare(dataset):
        # The label column the Trainer reads must be an integer class index; ``polarity``
        # is a float because the schema uses NaN to mean "not annotated", which an int
        # column cannot express.
        def tokenise(batch):
            first, second = encode_pair(tokenizer, batch["original"], batch["simplification"])
            return tokenizer(first, second, truncation=True, max_length=max_length)

        encoded = dataset.map(tokenise, batched=True)
        encoded = encoded.map(lambda batch: {"labels": [int(value) for value in batch["polarity"]]}, batched=True)
        return encoded.select_columns(["input_ids", "attention_mask", "labels"])

    train = prepare(splits["train"])
    if distill_weight > 0:
        train = train.add_column("distill_mask", distillation_mask(splits["train"]["corpus"], distill_scope))
    train = train.shuffle(seed=seed)
    dev_full = splits["dev"]
    dev = dev_full.shuffle(seed=seed).select(range(min(dev_sample, len(dev_full)))) if dev_sample else dev_full
    dev = prepare(dev)

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint)
    reusable, permutation = head_reuse_plan(getattr(config, "id2label", None))

    def load() -> Any:
        loaded = AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            num_labels=len(CLASS_NAMES),
            # A checkpoint fine-tuned for a different number of labels carries a head whose
            # shape will not match. Replacing it is the intent, not an accident.
            ignore_mismatched_sizes=True,
        )
        if reusable and permutation != list(range(len(CLASS_NAMES))):
            # The head survived because the shapes agreed, but its rows are in the
            # checkpoint's order and not ours. Permuting them costs two tensor copies and
            # saves the run from starting off a head that is right about everything except
            # which class is which.
            layer = output_layer(loaded)
            with torch.no_grad():
                index = torch.tensor(permutation, device=layer.weight.device)
                layer.weight.copy_(layer.weight[index])
                if layer.bias is not None:
                    layer.bias.copy_(layer.bias[index])
        return loaded

    model = load()
    # The teacher is the starting point itself, frozen: distillation only makes sense from
    # a head already on our label space, so a fresh head is refused rather than distilled.
    teacher = None
    if distill_weight > 0:
        if not reusable:
            raise click.ClickException("--distill-weight requires a checkpoint with an NLI head")
        teacher = load().eval().requires_grad_(False).to("cuda" if torch.cuda.is_available() else "cpu")
    if freeze_layers:
        freeze_bottom(model, freeze_layers)
    model.config.id2label = dict(enumerate(CLASS_NAMES))
    model.config.label2id = {name: index for index, name in enumerate(CLASS_NAMES)}
    align_padding(tokenizer, model)

    class StopOnDivergence(TrainerCallback):
        """Abort on the first non-finite loss or gradient norm.

        Without it a run that turns to NaN in its first hundred steps keeps the card for
        another three hours and then reports the floor.
        """

        # La signature est imposee par TrainerCallback : seuls state et logs servent
        # ici, les trois autres arguments sont passes par le Trainer quoi qu'il arrive.
        def on_log(self, args, state, control, logs=None, **kwargs):  # pylint: disable=unused-argument
            if (fault := divergent_log(logs)) is not None:
                raise DivergenceError(
                    f"{fault} au pas {state.global_step} : " "l'entrainement a diverge, la cellule est abandonnee"
                )

    class DistillingTrainer(Trainer):
        """Cross-entropy plus, when asked, the KL towards the frozen original model."""

        def compute_loss(self, model, inputs, return_outputs=False, **_kwargs):  # pylint: disable=arguments-differ
            mask = inputs.pop("distill_mask", None)
            outputs = model(**inputs)
            loss = outputs.loss
            if teacher is not None:
                with torch.no_grad():
                    target = teacher(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
                loss = loss + distill_weight * distillation_loss(outputs.logits, target, distill_temperature, mask)
            return (loss, outputs) if return_outputs else loss

    trainer = DistillingTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{output_dir}/hf",
            seed=seed,
            num_train_epochs=epochs,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            gradient_accumulation_steps=grad_accum,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            # The optimiser and scheduler states double a checkpoint's size and are useless
            # here: nothing resumes a run mid-training, a killed cell restarts from zero.
            # On deberta-v3-large that is the difference between 2.5 and 4.9 GB per cell.
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_steps=100,
            report_to=[],
            # The distillation mask is not a model input: kept for compute_loss to pop.
            remove_unused_columns=teacher is None,
            fp16=False,
            bf16=bf16,
        ),
        train_dataset=train,
        eval_dataset=dev,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[StopOnDivergence()],
    )
    trainer.train()

    def evaluate(dataset) -> dict[str, Any]:
        output = trainer.predict(prepare(dataset))
        return summarise(np.asarray(output.predictions).argmax(axis=-1), np.asarray(output.label_ids))

    results: dict[str, Any] = {
        "checkpoint": checkpoint,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "train_rows": len(train),
        "pretrained_head_reused": reusable,
        "pretrained_head_permutation": permutation,
        "distill": {"weight": distill_weight, "temperature": distill_temperature, "scope": distill_scope},
        "frozen_layers": freeze_layers,
        # The full test split, never sampled: the dev sample is a speed decision for model
        # selection and must not leak into the reported numbers.
        "test": evaluate(splits["test"]),
        "probes": {name: evaluate(probes[name]) for name in probes},
    }

    # Nothing is written before the result is known to be a result. A metrics.json on
    # disk is what every downstream aggregation treats as "this cell succeeded".
    for name, summary in [("test", results["test"]), *results["probes"].items()]:
        if (fault := degenerate(summary)) is not None:
            raise DivergenceError(f"{name} : {fault}, la cellule n'est pas ecrite")

    with open(f"{output_dir}/metrics.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    if keep_model:
        trainer.save_model(f"{output_dir}/model")
        tokenizer.save_pretrained(f"{output_dir}/model")

    # The Trainer's own checkpoint directory exists so that load_best_model_at_end has
    # something to reload from. Once the best model is in memory and the metrics are
    # written, it is dead weight: 4.9 GB per large cell, which over a 140-cell grid is
    # 300 GB nobody budgeted for. It filled souris to zero bytes on the first night.
    shutil.rmtree(f"{output_dir}/hf", ignore_errors=True)

    test = results["test"]
    click.echo(f"test     exactitude {test['accuracy']:.4f}  macro-F1 {test['macro_f1']:.4f}  {test['f1']}")
    for name, got in results["probes"].items():
        click.echo(f"sonde {name:8} exactitude {got['accuracy']:.4f}  macro-F1 {got['macro_f1']:.4f}")
    click.echo(f"metriques : {output_dir}/metrics.json")

    # The process exits right after, but the cache release makes the footprint readable
    # when several runs share a card.
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
