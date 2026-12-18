"""Methods to evaluate peptide-spectrum predictions."""

import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
from spectrum_utils.utils import mass_diff


def aa_match_prefix(
    peptide1: List[str],
    peptide2: List[str],
    aa_dict: Dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> Tuple[np.ndarray, bool]:
    """
    Find the matching prefix amino acids between two peptide sequences.

    This is a similar evaluation criterion as used by DeepNovo.

    Parameters
    ----------
    peptide1 : List[str]
        The first tokenized peptide sequence to be compared.
    peptide2 : List[str]
        The second tokenized peptide sequence to be compared.
    aa_dict : Dict[str, float]
        Mapping of amino acid tokens to their mass values.
    cum_mass_threshold : float
        Mass threshold in Dalton to accept cumulative mass-matching amino acid
        sequences.
    ind_mass_threshold : float
        Mass threshold in Dalton to accept individual mass-matching amino acids.

    Returns
    -------
    aa_matches : np.ndarray of length max(len(peptide1), len(peptide2))
        Boolean flag indicating whether each paired-up amino acid matches across
        both peptide sequences.
    pep_match : bool
        Boolean flag to indicate whether the two peptide sequences fully match.
    """
    aa_matches = np.zeros(max(len(peptide1), len(peptide2)), np.bool_)
    # Find longest mass-matching prefix.
    i1, i2, cum_mass1, cum_mass2 = 0, 0, 0.0, 0.0
    while i1 < len(peptide1) and i2 < len(peptide2):
        aa_mass1 = aa_dict.get(peptide1[i1], 0)
        aa_mass2 = aa_dict.get(peptide2[i2], 0)
        if (
            abs(mass_diff(cum_mass1 + aa_mass1, cum_mass2 + aa_mass2, True))
            < cum_mass_threshold
        ):
            aa_matches[max(i1, i2)] = (
                abs(mass_diff(aa_mass1, aa_mass2, True)) < ind_mass_threshold
            )
            i1, i2 = i1 + 1, i2 + 1
            cum_mass1, cum_mass2 = cum_mass1 + aa_mass1, cum_mass2 + aa_mass2
        elif cum_mass2 + aa_mass2 > cum_mass1 + aa_mass1:
            i1, cum_mass1 = i1 + 1, cum_mass1 + aa_mass1
        else:
            i2, cum_mass2 = i2 + 1, cum_mass2 + aa_mass2
    return aa_matches, aa_matches.all()


def aa_match_prefix_suffix(
    peptide1: List[str],
    peptide2: List[str],
    aa_dict: Dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> Tuple[np.ndarray, bool]:
    """
    Find the matching prefix and suffix amino acids between two peptide
    sequences.

    Parameters
    ----------
    peptide1 : List[str]
        The first tokenized peptide sequence to be compared.
    peptide2 : List[str]
        The second tokenized peptide sequence to be compared.
    aa_dict : Dict[str, float]
        Mapping of amino acid tokens to their mass values.
    cum_mass_threshold : float
        Mass threshold in Dalton to accept cumulative mass-matching amino acid
        sequences.
    ind_mass_threshold : float
        Mass threshold in Dalton to accept individual mass-matching amino acids.

    Returns
    -------
    aa_matches : np.ndarray of length max(len(peptide1), len(peptide2))
        Boolean flag indicating whether each paired-up amino acid matches across
        both peptide sequences.
    pep_match : bool
        Boolean flag to indicate whether the two peptide sequences fully match.
    """
    # Find longest mass-matching prefix.
    aa_matches, pep_match = aa_match_prefix(
        peptide1, peptide2, aa_dict, cum_mass_threshold, ind_mass_threshold
    )
    # No need to evaluate the suffixes if the sequences already fully match.
    if pep_match:
        return aa_matches, pep_match
    # Find longest mass-matching suffix.
    i1, i2 = len(peptide1) - 1, len(peptide2) - 1
    i_stop = np.argwhere(~aa_matches)[0]
    cum_mass1, cum_mass2 = 0.0, 0.0
    while i1 >= i_stop and i2 >= i_stop:
        aa_mass1 = aa_dict.get(peptide1[i1], 0)
        aa_mass2 = aa_dict.get(peptide2[i2], 0)
        if (
            abs(mass_diff(cum_mass1 + aa_mass1, cum_mass2 + aa_mass2, True))
            < cum_mass_threshold
        ):
            aa_matches[max(i1, i2)] = (
                abs(mass_diff(aa_mass1, aa_mass2, True)) < ind_mass_threshold
            )
            i1, i2 = i1 - 1, i2 - 1
            cum_mass1, cum_mass2 = cum_mass1 + aa_mass1, cum_mass2 + aa_mass2
        elif cum_mass2 + aa_mass2 > cum_mass1 + aa_mass1:
            i1, cum_mass1 = i1 - 1, cum_mass1 + aa_mass1
        else:
            i2, cum_mass2 = i2 - 1, cum_mass2 + aa_mass2
    return aa_matches, aa_matches.all()


def aa_match(
    peptide1: List[str] | None,
    peptide2: List[str] | None,
    aa_dict: Dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
    mode: str = "best",
) -> Tuple[np.ndarray, bool]:
    """
    Find the matching amino acids between two peptide sequences.

    Parameters
    ----------
    peptide1 : List[str] | None,
        The first tokenized peptide sequence to be compared.
    peptide2 : List[str] | None
        The second tokenized peptide sequence to be compared.
    aa_dict : Dict[str, float]
        Mapping of amino acid tokens to their mass values.
    cum_mass_threshold : float
        Mass threshold in Dalton to accept cumulative mass-matching amino acid
        sequences.
    ind_mass_threshold : float
        Mass threshold in Dalton to accept individual mass-matching amino acids.
    mode : {"best", "forward", "backward"}
        The direction in which to find matching amino acids.

    Returns
    -------
    aa_matches : np.ndarray of length max(len(peptide1), len(peptide2))
        Boolean flag indicating whether each paired-up amino acid matches across
        both peptide sequences.
    pep_match : bool
        Boolean flag to indicate whether the two peptide sequences fully match.
    """
    if peptide1 is None and peptide2 is None:
        return np.empty(0, dtype=bool), False
    elif peptide1 is None or peptide2 is None:
        peptide = peptide1 if peptide2 is None else peptide2
        return np.zeros(len(peptide), dtype=bool), False
    elif mode == "best":
        return aa_match_prefix_suffix(
            peptide1, peptide2, aa_dict, cum_mass_threshold, ind_mass_threshold
        )
    elif mode == "forward":
        return aa_match_prefix(
            peptide1, peptide2, aa_dict, cum_mass_threshold, ind_mass_threshold
        )
    elif mode == "backward":
        aa_matches, pep_match = aa_match_prefix(
            list(reversed(peptide1)),
            list(reversed(peptide2)),
            aa_dict,
            cum_mass_threshold,
            ind_mass_threshold,
        )
        return aa_matches[::-1], pep_match
    else:
        raise ValueError("Unknown evaluation mode")


def aa_match_batch(
    peptides1: Iterable,
    peptides2: Iterable,
    aa_dict: Dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
    mode: str = "best",
) -> Tuple[List[Tuple[np.ndarray, bool]], int, int]:
    """
    Find the matching amino acids between multiple pairs of peptide sequences.

    Parameters
    ----------
    peptides1 : Iterable
        The first list of peptide sequences to be compared.
    peptides2 : Iterable
        The second list of peptide sequences to be compared.
    aa_dict : Dict[str, float]
        Mapping of amino acid tokens to their mass values.
    cum_mass_threshold : float
        Mass threshold in Dalton to accept cumulative mass-matching amino acid
        sequences.
    ind_mass_threshold : float
        Mass threshold in Dalton to accept individual mass-matching amino acids.
    mode : {"best", "forward", "backward"}
        The direction in which to find matching amino acids.

    Returns
    -------
    aa_matches_batch : List[Tuple[np.ndarray, bool]]
        For each pair of peptide sequences: (i) boolean flags indicating whether
        each paired-up amino acid matches across both peptide sequences, (ii)
        boolean flag to indicate whether the two peptide sequences fully match.
    n_aa1: int
        Total number of amino acids in the first list of peptide sequences.
    n_aa2: int
        Total number of amino acids in the second list of peptide sequences.
    """
    aa_matches_batch, n_aa1, n_aa2 = [], 0, 0
    for peptide1, peptide2 in zip(peptides1, peptides2):
        # Split peptides into individual AAs if necessary.
        if isinstance(peptide1, str):
            peptide1 = re.split(r"(?<=.)(?=[A-Z])", peptide1)

        if isinstance(peptide2, str):
            peptide2 = re.split(r"(?<=.)(?=[A-Z])", peptide2)

        n_aa1 += 0 if peptide1 is None else len(peptide1)
        n_aa2 += 0 if peptide2 is None else len(peptide2)
        aa_matches_batch.append(
            aa_match(
                peptide1,
                peptide2,
                aa_dict,
                cum_mass_threshold,
                ind_mass_threshold,
                mode,
            )
        )
    return aa_matches_batch, n_aa1, n_aa2


def aa_match_metrics(
    aa_matches_batch: List[Tuple[np.ndarray, bool]],
    n_aa_true: int,
    n_aa_pred: int,
) -> Tuple[float, float, float]:
    """
    Calculate amino acid and peptide-level evaluation metrics.

    Parameters
    ----------
    aa_matches_batch : List[Tuple[np.ndarray, bool]]
        For each pair of peptide sequences: (i) boolean flags indicating whether
        each paired-up amino acid matches across both peptide sequences, (ii)
        boolean flag to indicate whether the two peptide sequences fully match.
    n_aa_true: int
        Total number of amino acids in the true peptide sequences.
    n_aa_pred: int
        Total number of amino acids in the predicted peptide sequences.

    Returns
    -------
    aa_precision: float
        The number of correct AA predictions divided by the number of predicted
        AAs.
    aa_recall: float
        The number of correct AA predictions divided by the number of true AAs.
    pep_precision: float
        The number of correct peptide predictions divided by the number of
        peptides.
    """
    n_aa_correct = sum(
        [aa_matches[0].sum() for aa_matches in aa_matches_batch]
    )
    aa_precision = n_aa_correct / (n_aa_pred + 1e-8)
    aa_recall = n_aa_correct / (n_aa_true + 1e-8)
    pep_precision = sum([aa_matches[1] for aa_matches in aa_matches_batch]) / (
        len(aa_matches_batch) + 1e-8
    )
    return float(aa_precision), float(aa_recall), float(pep_precision)


def aa_precision_recall(
    aa_scores_correct: List[float],
    aa_scores_all: List[float],
    n_aa_total: int,
    threshold: float,
) -> Tuple[float, float]:
    """
    Calculate amino acid level precision and recall at a given score threshold.

    Parameters
    ----------
    aa_scores_correct : List[float]
        Amino acids scores for the correct amino acids predictions.
    aa_scores_all : List[float]
        Amino acid scores for all amino acids predictions.
    n_aa_total : int
        The total number of amino acids in the predicted peptide sequences.
    threshold : float
        The amino acid score threshold.

    Returns
    -------
    aa_precision: float
        The number of correct amino acid predictions divided by the number of
        predicted amino acids.
    aa_recall: float
        The number of correct amino acid predictions divided by the total number
        of amino acids.
    """
    n_aa_correct = sum([score > threshold for score in aa_scores_correct])
    n_aa_predicted = sum([score > threshold for score in aa_scores_all])
    return n_aa_correct / n_aa_predicted, n_aa_correct / n_aa_total


# A residue token is an amino acid with optional mass modification(s), or a
# standalone (N-terminal) modification such as "+43.006-17.027".
_TOKEN_PATTERN = re.compile(r"(?:[+-]\d*\.?\d+)+|[A-Z](?:[+-]\d*\.?\d+)*")


def tokenize_peptide(peptide: str) -> List[str]:
    """
    Split a peptide string into residue tokens.

    Parameters
    ----------
    peptide : str
        The peptide sequence, possibly containing gap tokens ("X").

    Returns
    -------
    List[str]
        The residue tokens, e.g. "+42.011PEM+15.995X" ->
        ["+42.011", "P", "E", "M+15.995", "X"].
    """
    return _TOKEN_PATTERN.findall(peptide)


def extract_tags(
    peptide: str,
    aa_scores: Iterable[float],
    min_tag_len: int = 1,
    gap_token: str = "X",
) -> List[Tuple[str, int, float]]:
    """
    Extract the sequence tags from a gapped peptide prediction.

    Tags are the maximal runs of non-gap residues.

    Parameters
    ----------
    peptide : str
        The predicted peptide, with gaps marked by ``gap_token``.
    aa_scores : Iterable[float]
        The score of each residue token in ``peptide``.
    min_tag_len : int
        The minimum number of residues in a reported tag.
    gap_token : str
        The gap token.

    Returns
    -------
    List[Tuple[str, int, float]]
        For each tag: the tag sequence, its start token index in
        ``peptide``, and its score (the geometric mean of its residue
        scores).
    """
    tokens = tokenize_peptide(peptide)
    aa_scores = np.asarray(list(aa_scores), dtype=float)
    if len(tokens) != len(aa_scores):
        raise ValueError(
            f"Peptide {peptide} has {len(tokens)} residues but "
            f"{len(aa_scores)} amino acid scores"
        )
    tags, start = [], 0
    for i in range(len(tokens) + 1):
        if i == len(tokens) or tokens[i] == gap_token:
            if i - start >= min_tag_len and i > start:
                scores = np.clip(aa_scores[start:i], 1e-10, None)
                tags.append(
                    (
                        "".join(tokens[start:i]),
                        start,
                        float(np.exp(np.mean(np.log(scores)))),
                    )
                )
            start = i + 1
    return tags


def tag_match(tag: str, true_peptide: str) -> bool:
    """
    Check whether a tag exactly matches a contiguous part of a peptide.

    Matching is done on residue tokens, with I and L considered equal.

    Parameters
    ----------
    tag : str
        The predicted sequence tag (without gaps).
    true_peptide : str
        The ground truth peptide.

    Returns
    -------
    bool
        Whether ``tag`` is a contiguous subsequence of ``true_peptide``.
    """
    tag_tokens = tokenize_peptide(tag.replace("I", "L"))
    true_tokens = tokenize_peptide(true_peptide.replace("I", "L"))
    n = len(tag_tokens)
    if n == 0:
        return False
    return any(
        true_tokens[i : i + n] == tag_tokens
        for i in range(len(true_tokens) - n + 1)
    )


def aa_match_positional(
    true_peptide: str,
    pred_peptide: str,
    from_c_term: bool = True,
    gap_token: str = "X",
) -> Tuple[np.ndarray, bool]:
    """
    Match predicted to true residues by position.

    This is the natural matching for the non-autoregressive model, where
    each decoder slot predicts the residue at a fixed position. Mass-based
    matching (``aa_match``) does not apply to gapped predictions because the
    gap masses are unknown.

    Parameters
    ----------
    true_peptide : str
        The ground truth peptide.
    pred_peptide : str
        The predicted peptide, possibly with gaps.
    from_c_term : bool
        Align positions from the C-terminus (the decoding order of a
        reversed decoder) rather than from the N-terminus.
    gap_token : str
        The gap token.

    Returns
    -------
    aa_matches : np.ndarray of length len(pred_peptide tokens)
        Whether each predicted residue matches the true residue at the
        same position; gaps are never matches.
    pep_match : bool
        Whether the full peptide is predicted correctly without gaps.
    """
    true_tokens = tokenize_peptide(true_peptide.replace("I", "L"))
    pred_tokens = tokenize_peptide(pred_peptide.replace("I", "L"))
    n_pred, n_true = len(pred_tokens), len(true_tokens)
    offset = n_true - n_pred if from_c_term else 0
    aa_matches = np.zeros(n_pred, dtype=bool)
    for i, token in enumerate(pred_tokens):
        j = i + offset
        if token != gap_token and 0 <= j < n_true:
            aa_matches[i] = token == true_tokens[j]
    pep_match = n_pred == n_true and bool(aa_matches.all())
    return aa_matches, pep_match
