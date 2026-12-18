"""Evaluate gapped / tag predictions from a Casanovo mzTab file.

Usage:
    python evaluations/tag_eval.py predictions.mztab annotated.mgf \
        --min-tag-len 4 --out tag_eval

Writes ``<out>.peptide_curve.tsv`` (peptide/tag-level precision vs
coverage) and ``<out>.aa_curve.tsv`` (residue-level precision vs coverage)
and prints a summary. Full (ungapped) predictions are correct if they match
the label exactly (I = L); tags extracted from gapped predictions are
correct if they exactly match a contiguous part of the label. Residues are
matched by position (aligned from the C-terminus).
"""

import argparse
import re

import numpy as np
import pandas as pd

from casanovo.denovo.evaluate import (
    aa_match_positional,
    extract_tags,
    tag_match,
    tokenize_peptide,
)


def read_mgf_sequences(mgf_path):
    """Return the SEQ= label of each spectrum, by index in the MGF file."""
    sequences, seq = [], None
    with open(mgf_path) as f:
        for line in f:
            line = line.strip()
            if line == "BEGIN IONS":
                seq = None
            elif line.startswith("SEQ="):
                seq = line[4:]
            elif line == "END IONS":
                sequences.append(seq)
    return sequences


def read_mztab_psms(mztab_path):
    with open(mztab_path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    header = next(r for r in rows if r[0] == "PSH")
    psms = pd.DataFrame([r for r in rows if r[0] == "PSM"], columns=header)
    psms["index"] = psms["spectra_ref"].map(
        lambda ref: int(re.search(r"index=(\d+)", ref).group(1))
    )
    psms["score"] = psms["search_engine_score[1]"].astype(float)
    psms["aa_scores"] = psms["opt_ms_run[1]_aa_scores"].map(
        lambda s: [float(x) for x in s.split(",")] if s else []
    )
    return psms


def precision_coverage(scores, correct, n_total):
    """Precision and coverage for every score threshold (descending)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    correct = np.asarray(correct, dtype=float)[order]
    n = np.arange(1, len(correct) + 1)
    return pd.DataFrame(
        dict(
            score=np.asarray(scores)[order],
            precision=np.cumsum(correct) / n,
            coverage=n / max(n_total, 1),
            n_correct=np.cumsum(correct).astype(int),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mztab")
    parser.add_argument("mgf")
    parser.add_argument("--min-tag-len", type=int, default=4)
    parser.add_argument("--out", default="tag_eval")
    args = parser.parse_args()

    labels = read_mgf_sequences(args.mgf)
    psms = read_mztab_psms(args.mztab)

    items, aa_scores_all, aa_correct_all = [], [], []
    for psm in psms.itertuples():
        true = labels[psm.index]
        if true is None:
            continue
        if "X" in tokenize_peptide(psm.sequence):
            for tag, _, score in extract_tags(
                psm.sequence, psm.aa_scores, args.min_tag_len
            ):
                items.append(("tag", tag, score, tag_match(tag, true)))
        else:
            _, pep_match = aa_match_positional(true, psm.sequence)
            items.append(("peptide", psm.sequence, psm.score, pep_match))
        matches, _ = aa_match_positional(true, psm.sequence)
        for token, score, match in zip(
            tokenize_peptide(psm.sequence), psm.aa_scores, matches
        ):
            if token != "X":
                aa_scores_all.append(score)
                aa_correct_all.append(match)

    items = pd.DataFrame(items, columns=["kind", "sequence", "score", "correct"])
    pep_curve = precision_coverage(items.score, items.correct, len(items))
    pep_curve["kind"] = items.kind.values[np.argsort(-items.score.values, kind="stable")]
    n_true_aa = sum(
        len(tokenize_peptide(s)) for s in labels if s is not None
    )
    aa_curve = precision_coverage(aa_scores_all, aa_correct_all, n_true_aa)
    pep_curve.to_csv(f"{args.out}.peptide_curve.tsv", sep="\t", index=False)
    aa_curve.to_csv(f"{args.out}.aa_curve.tsv", sep="\t", index=False)

    print(f"Spectra with predictions: {len(psms)}")
    for kind, group in items.groupby("kind"):
        print(
            f"{kind}s: {len(group)}, correct: {int(group.correct.sum())} "
            f"({group.correct.mean():.3f})"
        )
    for target in (0.9, 0.95, 0.99):
        ok = pep_curve[pep_curve.precision >= target]
        n = int(ok.n_correct.max()) if len(ok) else 0
        print(f"Correct peptides + tags at precision >= {target}: {n}")
    print(
        f"AA precision at max coverage: {aa_curve.precision.iloc[-1]:.3f}, "
        f"AA coverage: {aa_curve.coverage.iloc[-1]:.3f}"
        if len(aa_curve)
        else "No residues predicted."
    )


if __name__ == "__main__":
    main()
