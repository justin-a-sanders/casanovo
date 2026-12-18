"""Plot peptide/tag precision for full-peptide and gapped (tag) models.

Usage:
    python evaluations/plot_tag_comparison.py labels.mgf --out prefix \
        --model "LABEL" FILE.mztab[:OFFSET] [...] --model ...

A prediction is correct if it has the same length as the label and every
non-gap residue matches the label residue at the same position (I = L);
predictions without gaps must therefore match exactly, and all-gap
predictions are never correct. Predictions are ranked by peptide score.

Two panels share the y-axis (precision of the predictions above a score
threshold):
  1. x = coverage: fraction of all test spectra with a prediction above
     the threshold (unpredicted spectra count against coverage).
  2. x = total residues: the number of non-gap residues reported by the
     predictions above the threshold, so that a model is not rewarded for
     reporting shorter (gapped) sequences.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_test import parse_file_arg, read_labels, read_mztab
from casanovo.denovo.evaluate import tokenize_peptide

# Reference categorical palette (light surface), slots in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#5c5c5c", "#e6e6e6"


def score_predictions(df, labels):
    correct, n_res = [], []
    for psm in df.itertuples():
        pred = [t.replace("I", "L") for t in tokenize_peptide(psm.seq)]
        true = [t.replace("I", "L") for t in tokenize_peptide(labels[psm.index])]
        is_gap = np.array([t == "X" for t in pred])
        n_res.append(int((~is_gap).sum()))
        correct.append(
            len(pred) == len(true)
            and (~is_gap).any()
            and all(g or p == t for p, t, g in zip(pred, true, is_gap))
        )
    return np.array(correct), np.array(n_res)


def curves(df, labels, n_spectra):
    correct, n_res = score_predictions(df, labels)
    order = np.argsort(-df.score.values, kind="stable")
    c, r = correct[order].astype(float), n_res[order]
    k = np.arange(1, len(c) + 1)
    return pd.DataFrame(
        dict(
            score=df.score.values[order],
            precision=np.cumsum(c) / k,
            coverage=k / n_spectra,
            total_residues=np.cumsum(r),
            correct_residues=np.cumsum(r * c),
            n_correct=np.cumsum(c).astype(int),
        )
    )


def style(ax, xlabel):
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--model", nargs="+", action="append", required=True)
    ap.add_argument("--out", default="tag_comparison")
    ap.add_argument("--ymin", type=float, default=0.0)
    args = ap.parse_args()

    labels = read_labels(args.labels)
    n_spectra = len(labels)
    n_true_res = sum(len(tokenize_peptide(s)) for s in labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    rows = []
    for color, (name, *files) in zip(SERIES, args.model):
        df = pd.concat([read_mztab(*parse_file_arg(f)) for f in files])
        cv = curves(df, labels, n_spectra)
        cv.to_csv(f"{args.out}.{name.replace(' ', '_')}.tsv", sep="\t", index=False)
        # Thin the curves for plotting.
        idx = np.unique(np.linspace(0, len(cv) - 1, 2000).astype(int))
        pts = cv.iloc[idx]
        for ax, x in zip(axes, (pts.coverage, pts.total_residues / 1e6)):
            ax.plot(x, pts.precision, color=color, linewidth=2, label=name)
        ok = cv[cv.precision >= 0.95]
        rows.append(dict(
            model=name,
            correct_all=int(cv.n_correct.iloc[-1]),
            precision_all=round(cv.precision.iloc[-1], 4),
            residues_all=int(cv.total_residues.iloc[-1]),
            correct_at_p95=int(ok.n_correct.max()) if len(ok) else 0,
            correct_residues_at_p95=int(ok.correct_residues.max()) if len(ok) else 0,
        ))

    axes[0].set_ylabel("Precision (peptides or gapped tags)", color=TEXT_2)
    style(axes[0], "Coverage (fraction of test spectra)")
    style(axes[1], f"Total residues reported (millions; test set has "
                   f"{n_true_res / 1e6:.2f}M)")
    axes[0].set_xlim(0, 1.02)
    axes[1].set_xlim(0, n_true_res / 1e6 * 1.02)
    axes[0].set_ylim(args.ymin, 1.005)
    axes[0].set_title("Precision vs. coverage", color=TEXT, loc="left")
    axes[1].set_title("Precision vs. total residues reported", color=TEXT,
                      loc="left")
    axes[0].legend(frameon=False, loc="lower left", labelcolor=TEXT)
    fig.text(
        0.01, 0.005,
        f"MSKB test set ({n_spectra:,} spectra). Correct = same length as the "
        "label and every non-gap residue matches (I = L); ranked by peptide score.",
        color=TEXT_2, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{args.out}.png", dpi=160)
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{args.out}.summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
