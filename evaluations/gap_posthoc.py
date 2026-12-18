"""Gap out low-confidence residues of predictions after the fact.

Usage:
    python evaluations/gap_posthoc.py in.mztab out.mztab --threshold 0.748
    python evaluations/gap_posthoc.py in.mztab out.mztab --gap-rate 0.15

Residues whose amino acid score is below the threshold are replaced by the
gap token "X". With ``--gap-rate``, the threshold is set so that this
fraction of all residues is gapped. As for the gap model's own predictions,
the peptide score of a gapped prediction becomes the geometric mean of its
non-gap residue scores (0 if all residues are gapped), and its calculated
m/z is set to null.
"""

import argparse

import numpy as np

from casanovo.denovo.evaluate import tokenize_peptide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mztab_in")
    ap.add_argument("mztab_out")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", type=float)
    group.add_argument("--gap-rate", type=float)
    args = ap.parse_args()

    lines = open(args.mztab_in).read().splitlines()
    header = next(l.split("\t") for l in lines if l.startswith("PSH"))
    col = {name: i for i, name in enumerate(header)}
    aa_col = next(c for c in header if c.endswith("aa_scores"))

    def scores(row):
        s = row[col[aa_col]]
        return np.array([float(x) for x in s.split(",")]) if s else np.array([])

    rows = [l.split("\t") for l in lines if l.startswith("PSM")]
    threshold = args.threshold
    if threshold is None:
        threshold = float(
            np.quantile(np.concatenate([scores(r) for r in rows]), args.gap_rate)
        )

    n_res = n_gap = n_skipped = 0
    out = []
    for line in lines:
        if not line.startswith("PSM"):
            out.append(line)
            continue
        row = line.split("\t")
        tokens = tokenize_peptide(row[col["sequence"]])
        aa = scores(row)
        if len(tokens) != len(aa):
            n_skipped += 1
            out.append(line)
            continue
        gap = aa < threshold
        n_res += len(aa)
        n_gap += int(gap.sum())
        if gap.any():
            row[col["sequence"]] = "".join(
                "X" if g else t for t, g in zip(tokens, gap)
            )
            row[col["search_engine_score[1]"]] = str(
                float(np.exp(np.mean(np.log(np.clip(aa[~gap], 1e-10, 1)))))
                if (~gap).any()
                else 0.0
            )
            row[col["calc_mass_to_charge"]] = "null"
        out.append("\t".join(row))
    with open(args.mztab_out, "w") as f:
        f.write("\n".join(out) + "\n")
    print(
        f"threshold {threshold:.4f}: gapped {n_gap}/{n_res} residues "
        f"({n_gap / max(n_res, 1):.3f}); {n_skipped} PSMs left unchanged "
        f"(token/score count mismatch)"
    )


if __name__ == "__main__":
    main()
