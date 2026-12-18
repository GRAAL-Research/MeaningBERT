"""Comparaison des combinaisons de la similarite et de la probabilite de contradiction a retention d'entailments egale.

Repond a la revue rGg8 : le seuil fixe du tableau de decision compare des echelles a des retentions
differentes, et ne separe pas l'effet de la probabilite de contradiction de celui du signe.
On fixe ici le nombre d'entailments gardes et on compte ce que chaque combinaison accepte.
La combinaison de type MENLI utilise 1 - p_contra a la place de p_E - p_C (p_E n'est pas stocke) et un poids fixe.
Lit les sorties par paire de results/v3, ecrit paper/v3/table_matched.tex.
"""

import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
V3 = os.path.join(ROOT, "results", "v3")
RETENTION = 0.985  # part d'entailments gardes visee ; le seuil garde 1 382 sur 1 404
WEIGHT = 0.5  # poids de la probabilite dans la moyenne ponderee de type MENLI, non regle


def load(path):
    with open(path, encoding="utf-8") as handle:
        return np.array(json.load(handle)["p_contradiction"])


def cell(arr, col):
    """Mean with the standard deviation as a LaTeX subscript, thousands separated by ``{,}``."""
    return f"{arr[:, col].mean():,.2f}$_{{\\pm {arr[:, col].std():.2f}}}$".replace(",", "{,}")


def accepted(score, truth):
    entail = truth == 0
    threshold = np.quantile(score[entail], 1 - RETENTION)
    kept = score >= threshold
    return int((kept & (truth == 2)).sum()), int((kept & (truth == 1)).sum()), int((kept & entail).sum())


def combinations(magnitude, p):
    return {
        "signed": magnitude * (1 - 2 * p),
        "nonneg": magnitude * (1 - p),
        "menli": (1 - WEIGHT) * magnitude / 100 + WEIGHT * (1 - p),
    }


def main():
    with open(os.path.join(V3, "pairs-zs-test.json"), encoding="utf-8") as handle:
        shelf = json.load(handle)
    magnitude = np.array(shelf["magnitude"])
    truth = np.array(shelf["truth"])
    p_shelf = np.array(shelf["p_contradiction"])
    tuned = {
        "RAW": [load(os.path.join(V3, "pairs-nli-test.json"))]
        + [
            load(f)
            for f in sorted(glob.glob(os.path.join(V3, "seeds-composition", "pairs-seed*.json")))
            if "seed42" not in f
        ],
        "AUG+LEX": [
            load(f) for f in sorted(glob.glob(os.path.join(V3, "seeds-composition", "pairs-fulllex-seed*.json")))
        ],
    }
    base = accepted(magnitude, truth)
    names = {"signed": "Signed product", "nonneg": r"Non-negative, $m(1-p)$", "menli": "MENLI-style average"}
    lines = [
        "% Genere par src/figures_generator/matched_retention.py. Ne pas editer a la main.",
        r"\begin{table}[t]",
        r"\centering\small",
        r"\begin{tabular}{l cc}",
        r"\toprule",
        r"Combination & Contra. & Neutral \\",
        r"\midrule",
        rf"Magnitude alone & {base[0]} & {base[1]:,} \\".replace(",", "{,}"),
        r"\multicolumn{3}{l}{\emph{Off-the-shelf head}} \\",
    ]
    for key, score in combinations(magnitude, p_shelf).items():
        c, n, _ = accepted(score, truth)
        lines.append(rf"\quad {names[key]} & {c} & {n:,} \\".replace(f"{n:,}", f"{n:,}".replace(",", "{,}")))
    for label, heads in tuned.items():
        lines.append(rf"\multicolumn{{3}}{{l}}{{\emph{{Ours, \textsc{{{label.lower()}}}}}}} \\")
        results = {key: [] for key in names}
        for p in heads:
            for key, score in combinations(magnitude, p).items():
                results[key].append(accepted(score, truth)[:2])
        for key, name in names.items():
            arr = np.array(results[key], dtype=float)
            lines.append(rf"\quad {name} & {cell(arr, 0)} & {cell(arr, 1)} \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Pairs accepted per gold class at a fixed share of entailments kept, 1{,}382 of 1{,}404 ($98.43\%$), "
        r"SICK test half (712 contradictions, 2{,}000 neutral). "
        r"Ours: mean with standard deviation as subscript over ten heads.}",
        r"\label{tab:matched}",
        r"\end{table}",
    ]
    out = os.path.join(ROOT, "paper", "v3", "table_matched.tex")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
