## v3 (signed scale)

- New metric output: a signed scale on [-100, 100] that composes a MeaningBERT checkpoint (how close) with a separate
  polarity head (same or opposite). Unrelated sentences score 0 and contradictions score below it.
- Paper: *Unrelated Is Not Opposed: A Signed Scale for Meaning Preservation* (`paper/v3`).
- Code: polarity corpus builder and lexical augmentation (`src/data`), polarity head training (`src/training`),
  composition, one-word edits and sanity suites (`src/diagnostics`), tables and figures of the paper
  (`src/figures_generator`).
- Results: every number of the paper is a file of `results/v3`.
- Repository layout and an artifact map per generation (v1, v2, v3) in the README.

## v2

- Corpus merged from several annotated simplification corpora, bounded output head, symmetry test and the `large` and
  `base` checkpoints (subfolders of the hub repository). Summaries in `results/v2-runs` and `results/grid`.

## v1 (Beta 0.1)

- Initial release of the MeaningBERT weights usable with HuggingFace Model Card and Metrics.
- Hash number of the model `21845c0cc85a2e8e16c89bb0053f489095cf64c5b19e9c3865d3e10047aba51b`.

