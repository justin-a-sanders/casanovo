"""Compare de novo predictions from several models on an annotated test set.

Usage:
    python evaluations/compare_test.py labels.mgf --out prefix \
        --model NAME FILE.mztab[:OFFSET] [FILE.mztab[:OFFSET] ...] \
        --model NAME2 ...

``OFFSET`` is added to each mzTab ``index=i`` spectrum reference, so that
predictions for contiguous shards of ``labels.mgf`` can be combined.
Handles both this branch's mzTab output (mass-notation sequences) and
Casanovo v5 output (ProForma in ``opt_global_cv_MS:1003169_...``).

Metrics follow the standard Casanovo evaluation: amino acids and peptides
are matched by mass (``evaluate.aa_match``), and precision/coverage are
computed over all spectra in the label file (spectra without a prediction
count as unpredicted).
"""

import argparse
import re

import numpy as np
import pandas as pd
import yaml

from casanovo.denovo.evaluate import aa_match, tokenize_peptide

PROFORMA_MODS = {
    "C[Carbamidomethyl]": "C+57.021",
    "M[Oxidation]": "M+15.995",
    "N[Deamidated]": "N+0.984",
    "Q[Deamidated]": "Q+0.984",
}
PROFORMA_NTERM = {
    "Acetyl": "+42.011",
    "Carbamyl": "+43.006",
    "Ammonia-loss": "-17.027",
}


def proforma_to_casanovo(seq):
    """Convert Casanovo v5 ProForma to Casanovo mass notation."""
    nterm = ""
    m = re.match(r"^((?:\[[^\]]+\])+)-", seq)
    if m:
        mods = re.findall(r"\[([^\]]+)\]", m.group(1))
        nterm = "".join(PROFORMA_NTERM[mod] for mod in mods)
        seq = seq[m.end():]
    for pf, cn in PROFORMA_MODS.items():
        seq = seq.replace(pf, cn)
    if "[" in seq:
        raise ValueError(f"Unknown ProForma modification in {seq}")
    return nterm + seq


def parse_file_arg(arg):
    """Split ``FILE[:OFFSET]`` into (file, offset)."""
    path, _, offset = arg.partition(":")
    return path, int(offset or 0)


def read_labels(mgf_path):
    labels, seq = [], None
    with open(mgf_path) as f:
        for line in f:
            if line.startswith("BEGIN IONS"):
                seq = None
            elif line.startswith("SEQ="):
                seq = line[4:].strip()
            elif line.startswith("END IONS"):
                labels.append(seq)
    return labels


def read_mztab(path, offset):
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    header = next(r for r in rows if r[0] == "PSH")
    df = pd.DataFrame([r for r in rows if r[0] == "PSM"], columns=header)
    pf_col = "opt_global_cv_MS:1003169_proforma_peptidoform_sequence"
    if pf_col in df:
        df["seq"] = df[pf_col].map(proforma_to_casanovo)
    else:
        df["seq"] = df["sequence"]
    aa_col = next(c for c in df.columns if c.endswith("aa_scores"))
    df["aa_scores"] = df[aa_col].map(
        lambda s: np.array([float(x) for x in s.split(",")]) if s else np.array([])
    )
    df["index"] = offset + df["spectra_ref"].map(
        lambda r: int(re.search(r"index=(\d+)", r).group(1))
    )
    df["score"] = df["search_engine_score[1]"].astype(float)
    return df[["index", "seq", "score", "aa_scores"]]


def curve(scores, correct, n_total):
    order = np.argsort(-np.asarray(scores), kind="stable")
    c = np.asarray(correct, dtype=float)[order]
    k = np.arange(1, len(c) + 1)
    prec = np.cumsum(c) / k
    return pd.DataFrame(
        dict(score=np.asarray(scores)[order], precision=prec,
             coverage=k / n_total, n_correct=np.cumsum(c).astype(int))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--model", nargs="+", action="append", required=True)
    ap.add_argument("--config", default="casanovo/config.yaml")
    ap.add_argument("--out", default="compare")
    args = ap.parse_args()

    aa_dict = yaml.safe_load(open(args.config))["residues"]
    labels = read_labels(args.labels)
    n_spectra = len(labels)
    n_true_aa = sum(len(tokenize_peptide(s)) for s in labels)
    rows = []
    for name, *files in args.model:
        df = pd.concat([read_mztab(*parse_file_arg(f)) for f in files])
        assert df["index"].is_unique, f"{name}: duplicate spectrum indices"
        n_aa_match = n_aa_pred = 0
        pep_correct = []
        for psm in df.itertuples():
            pred = tokenize_peptide(psm.seq)
            true = tokenize_peptide(labels[psm.index])
            matches, pep_match = aa_match(true, pred, aa_dict, mode="best")
            pep_correct.append(pep_match)
            # As in Casanovo's evaluation: total matched residues over the
            # number of predicted (precision) or true (recall) residues.
            n_aa_match += int(matches.sum())
            n_aa_pred += len(pred)
        pep = curve(df.score.values, pep_correct, n_spectra)
        pep.to_csv(f"{args.out}.{name}.peptide_curve.tsv", sep="\t", index=False)

        def n_at(c, p):
            ok = c[c.precision >= p]
            return int(ok.n_correct.max()) if len(ok) else 0

        rows.append(dict(
            model=name,
            predicted=len(df),
            pep_correct=int(np.sum(pep_correct)),
            pep_recall=np.sum(pep_correct) / n_spectra,
            pep_precision=np.mean(pep_correct),
            pep_auc=np.trapz(pep.precision, pep.coverage),
            correct_at_p90=n_at(pep, 0.90),
            correct_at_p95=n_at(pep, 0.95),
            correct_at_p99=n_at(pep, 0.99),
            aa_precision=n_aa_match / n_aa_pred,
            aa_recall=n_aa_match / n_true_aa,
        ))
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{args.out}.summary.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"Test spectra: {n_spectra}")
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
