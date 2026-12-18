# Code map

The code serves three generations of MeaningBERT. The [top-level README](../README.md) says which paper and which
artifacts belong to which one. Every command runs from the repository root with `PYTHONPATH=src`.

| Folder | Role | Generation |
|---|---|---|
| `data/` | Loaders for each corpus (`loaders/`), merge, harmonisation, stratified splits, augmentation; `build_polarity_corpus.py` and `build_lexical_augmentation.py` build the polarity corpus | v2, v3 |
| `training/` | `few_shot_training.py` (v1 and v2 magnitude head), `train_polarity.py` (v3 polarity head), launchers and grid planners (`run_*.sh`, `plan_polarity_grid.py`) | v1, v2, v3 |
| `diagnostics/` | Measurements: sanity suites, symmetry, leakage and calibration audits (v2); `composition.py`, `minimal_pairs.py`, `cross_task.py`, `dissociation.py`, `signed_on_simplification.py` (v3) | v2, v3 |
| `figures_generator/` | Turns result files into the tables and figures of the papers: `analyse_v3.py`, `figures_composition.py`, `matched_retention.py`, `minimal_pairs_table.py` (v3) | v1, v2, v3 |
| `meaningbert/` | `MeaningBERTScorer`, the scorer that reads the output head of a checkpoint and always returns 0 to 100 | v2 |

## Reproduce the 2023 article (v1)

The codebase is a refactoring of the one used for the
[article](https://www.frontiersin.org/articles/10.3389/frai.2023.1223924/full), so the numbers differ slightly. The
article draws ten train/dev/test splits, one per seed, and generates the data augmentation at run time from that seed.
This version uses the public dataset with seed `42`, so a sweep only changes the model initialisation. Run
`python src/training/few_shot_training.py --data_augmentation=True`. Install the dependencies with
`pip install -e ".[training]"`.

### Install LENS

LENS needs a modified version that fixes the broken PyPI build between sentence-transformers (torch version),
sentencepiece and Pandas: `pip install git+https://github.com/davebulaval/LENS`. The coverage-model weights are in the
[dependencies release](https://github.com/GRAAL-Research/MeaningBERT/releases/tag/dependencies_model_release).

### Install QuestEval

QuestEval needs a modified version that fixes the broken build with SpaCy:
`pip install git+https://github.com/davebulaval/QuestEval`, with the same weights as above.

### Install BLEURT

`pip install git+https://github.com/google-research/bleurt`.
