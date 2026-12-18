"""Precursor mass-constrained decoding for the non-autoregressive model.

The non-autoregressive decoder predicts an independent distribution over
tokens at every slot, so the greedy (per-slot argmax) peptide frequently does
not match the precursor mass. Given the full matrix of per-slot
log-probabilities saved at inference time (see ``Spec2Pep.save_logits``),
this module finds the highest-scoring decoding path whose mass matches the
precursor m/z.

A path of length L consists of residues at slots 0..L-1 (in decoding order)
followed by the stop token at slot L; its score is

    sum_{i < L} log p_i(r_i) + log p_L($),

i.e. the log-likelihood the model was trained to maximize (slots after the
stop token are padding and ignored). Because slots are conditionally
independent given the spectrum, the best completion of a partial path
depends only on its slot index and its mass, so partial paths with
(numerically) identical mass at the same slot can be merged, keeping the
best-scoring one (dynamic programming over mass). Since all log-probabilities
are <= 0, partial paths scoring no better than the best complete path found
so far can be discarded. The only approximation is the cap of ``beam_size``
partial paths per slot.

Usage:
    python -m casanovo.denovo.mass_decoding predictions.logits.h5 out.mztab
"""

import argparse
import logging
import multiprocessing
import re
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import natsort
import numpy as np

from ..data import ms_io

logger = logging.getLogger("casanovo")

PROTON = 1.00727646688
H2O = 18.0105646837
C13_DIFF = 1.00335


def _is_nterm_mod(aa: str) -> bool:
    """Whether a token is a standalone N-terminal modification."""
    return aa[0] in "+-"


class MassDecoder:
    """
    Find the best precursor mass-matching path through slot log-probabilities.

    Parameters
    ----------
    idx2aa : Dict[int, str]
        The token index to residue mapping of the decoder.
    aa_masses : Dict[str, float]
        The residue masses.
    stop_token : int
        The index of the stop token.
    reverse : bool
        Whether the slots are in C- to N-terminal order (then N-terminal
        modifications can only be predicted directly before the stop
        token).
    precursor_mass_tol : float
        The precursor mass tolerance (ppm).
    isotope_error_range : Tuple[int, int]
        The isotope errors to allow.
    beam_size : int
        The maximum number of partial paths kept per slot.
    exclude_tokens : Sequence[str]
        Tokens that are never predicted (e.g. the gap token, whose mass is
        unknown).
    mass_resolution : float
        Partial paths at the same slot whose masses round to the same
        multiple of this value (Da) are merged.
    gap_token : Optional[str]
        If given, paths may contain this gap token (an unknown single
        residue). A path with g gaps matches the precursor if the precursor
        mass lies within the range spanned by its known residues plus g
        residues of the lightest to the heaviest residue mass.
    """

    def __init__(
        self,
        idx2aa: Dict[int, str],
        aa_masses: Dict[str, float],
        stop_token: int,
        reverse: bool = True,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        beam_size: int = 1000,
        exclude_tokens: Sequence[str] = ("X",),
        mass_resolution: float = 1e-4,
        gap_token: Optional[str] = None,
    ):
        self.idx2aa = idx2aa
        self.stop_token = stop_token
        self.reverse = reverse
        self.tol = precursor_mass_tol
        self.isotopes = np.arange(
            isotope_error_range[0], isotope_error_range[1] + 1
        )
        self.beam_size = beam_size
        self.mass_resolution = mass_resolution
        tokens = [
            i
            for i, aa in idx2aa.items()
            if i != stop_token and aa not in exclude_tokens and aa in aa_masses
        ]
        nterm = [i for i in tokens if _is_nterm_mod(idx2aa[i])]
        if not reverse and nterm:
            # In N- to C-terminal order, N-terminal modifications would have
            # to come first; not supported (Casanovo decodes in reverse).
            raise NotImplementedError("Only reversed decoders are supported")
        self.res_idx = np.array([i for i in tokens if i not in nterm])
        self.res_mass = np.array([aa_masses[idx2aa[i]] for i in self.res_idx])
        self.nterm_idx = np.array(nterm, dtype=int)
        self.nterm_mass = np.array(
            [aa_masses[idx2aa[i]] for i in self.nterm_idx]
        )
        gap_idx = [i for i, aa in idx2aa.items() if aa == gap_token]
        self.gap_idx = gap_idx[0] if gap_token is not None and gap_idx else None
        # The mass range of a single unknown residue.
        self.gap_min, self.gap_max = self.res_mass.min(), self.res_mass.max()
        # Extension tokens: residues, plus the gap if enabled.
        self.ext_idx = self.res_idx
        self.ext_mass = self.res_mass
        self.ext_gap = np.zeros(len(self.res_idx), dtype=int)
        if self.gap_idx is not None:
            self.ext_idx = np.append(self.res_idx, self.gap_idx)
            self.ext_mass = np.append(self.res_mass, 0.0)
            self.ext_gap = np.append(self.ext_gap, 1)

    def _targets(self, precursor_mz: float, charge: int):
        """The residue mass sums matching the precursor, and the tolerance."""
        targets = (
            precursor_mz - self.isotopes * C13_DIFF / charge - PROTON
        ) * charge - H2O
        # |calc_mz - obs_mz| / precursor_mz * 1e6 < tol in mass units.
        tol = self.tol * 1e-6 * precursor_mz * charge
        return targets, tol

    def _fits(
        self,
        mass: np.ndarray,
        precursor_mz: float,
        charge: int,
        n_gaps: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Whether paths match the precursor m/z.

        ``mass`` is the summed mass of the known residues; each of the
        ``n_gaps`` gaps can be any single residue.
        """
        n_gaps = 0 if n_gaps is None else n_gaps
        lo = mass + n_gaps * self.gap_min
        hi = mass + n_gaps * self.gap_max
        targets, tol = self._targets(precursor_mz, charge)
        ok = np.zeros(np.broadcast(lo, hi).shape, dtype=bool)
        for t in targets:
            ok |= (lo < t + tol) & (hi > t - tol)
        return ok

    def decode(
        self, log_probs: np.ndarray, precursor_mz: float, charge: int
    ) -> Optional[Tuple[List[int], float]]:
        """
        Find the best precursor-matching path.

        Parameters
        ----------
        log_probs : np.ndarray of shape (n_slots, n_tokens)
            The per-slot token log-probabilities.
        precursor_mz : float
            The precursor m/z.
        charge : int
            The precursor charge.

        Returns
        -------
        Optional[Tuple[List[int], float]]
            The token indices of the best path (in decoding order, without
            the stop token) and its log-likelihood, or None if no path
            matches the precursor.
        """
        log_probs = np.asarray(log_probs, dtype=np.float64)
        n_slots = log_probs.shape[0]
        charge = int(charge)
        targets, tol = self._targets(precursor_mz, charge)
        max_mass = targets.max() + tol

        # Beam of partial paths: scores, known-residue masses, numbers of
        # gaps, and per-slot back pointers.
        score, mass, n_gaps = np.zeros(1), np.zeros(1), np.zeros(1, dtype=int)
        parents, tokens = [], []
        best_score, best_end = -np.inf, None

        def trace(slot, beam_i, extra):
            path = list(extra)
            for s in range(slot - 1, -1, -1):
                path.append(tokens[s][beam_i])
                beam_i = parents[s][beam_i]
            return path[::-1]

        for i in range(n_slots):
            # Complete partial paths with the stop token at slot i.
            if i > 0:
                comp = score + log_probs[i, self.stop_token]
                comp[~self._fits(mass, precursor_mz, charge, n_gaps)] = -np.inf
                j = int(np.argmax(comp))
                if comp[j] > best_score:
                    best_score, best_end = comp[j], (i, j, ())
            # N-terminal modification at slot i, then stop at slot i + 1.
            if i > 0 and i + 1 < n_slots and len(self.nterm_idx):
                comp = (
                    score[:, None]
                    + log_probs[i, self.nterm_idx][None, :]
                    + log_probs[i + 1, self.stop_token]
                )
                fits = self._fits(
                    mass[:, None] + self.nterm_mass[None, :],
                    precursor_mz,
                    charge,
                    n_gaps[:, None],
                )
                comp[~fits] = -np.inf
                j, k = np.unravel_index(int(np.argmax(comp)), comp.shape)
                if comp[j, k] > best_score:
                    best_score = comp[j, k]
                    best_end = (i, j, (int(self.nterm_idx[k]),))
            # Extend partial paths with a residue (or gap) at slot i.
            cand_score = score[:, None] + log_probs[i, self.ext_idx][None, :]
            cand_mass = mass[:, None] + self.ext_mass[None, :]
            cand_gaps = n_gaps[:, None] + self.ext_gap[None, :]
            # All log-probabilities are <= 0, so a partial path can only
            # beat the best complete path if it already scores higher.
            keep = (cand_mass + cand_gaps * self.gap_min <= max_mass) & (
                cand_score > best_score
            )
            if not keep.any():
                break
            beam_i, res_j = np.nonzero(keep)
            cand_score = cand_score[keep]
            cand_mass, cand_gaps = cand_mass[keep], cand_gaps[keep]
            # Merge partial paths with the same mass and number of gaps
            # (keep the best).
            key = np.round(cand_mass / self.mass_resolution) * 256 + cand_gaps
            order = np.lexsort((-cand_score, key))
            first = np.ones(len(order), dtype=bool)
            first[1:] = key[order][1:] != key[order][:-1]
            order = order[first]
            if len(order) > self.beam_size:
                top = np.argpartition(-cand_score[order], self.beam_size)
                order = order[top[: self.beam_size]]
            score, mass = cand_score[order], cand_mass[order]
            n_gaps = cand_gaps[order]
            parents.append(beam_i[order])
            tokens.append(self.ext_idx[res_j[order]])

        if best_end is None:
            return None
        slot, beam_i, extra = best_end
        return [int(t) for t in trace(slot, beam_i, extra)], float(best_score)


def _greedy(log_probs: np.ndarray, stop_token: int, exclude: Sequence[int]):
    """The greedy per-slot argmax path, without the stop token."""
    lp = log_probs.copy()
    lp[:, 0] = -np.inf
    lp[:, list(exclude)] = -np.inf
    path = []
    for t in lp.argmax(axis=1):
        if t == stop_token:
            break
        path.append(int(t))
    return path


_worker = {}


def _init_worker(decoder_kwargs):
    _worker["decoder"] = MassDecoder(**decoder_kwargs)


def _decode_one(args):
    log_probs, precursor_mz, charge = args
    decoder = _worker["decoder"]
    log_probs = log_probs.astype(np.float32)
    result = decoder.decode(log_probs, precursor_mz, charge)
    if result is not None:
        return result[0], True
    exclude = [
        i
        for i, aa in decoder.idx2aa.items()
        if aa == "X" and decoder.gap_idx is None
    ]
    return _greedy(log_probs, decoder.stop_token, exclude), False


def decode_logits_file(
    logits_path: str,
    mztab_path: str,
    beam_size: int = 1000,
    precursor_mass_tol: Optional[float] = None,
    isotope_error_range: Optional[Tuple[int, int]] = None,
    n_workers: int = 1,
    allow_gaps: bool = False,
) -> Tuple[int, int]:
    """
    Mass-constrained decoding of a saved logits file into an mzTab file.

    For each spectrum, the best precursor-matching path is reported. If none
    exists, the greedy path is reported and its peptide score is reduced by
    1, as for Casanovo predictions that do not match the precursor.

    With ``allow_gaps`` (for models trained with the gap token), paths may
    contain gaps (see ``MassDecoder``); gapped peptides get the geometric
    mean of their non-gap residue scores as peptide score and no calculated
    m/z.

    Returns
    -------
    Tuple[int, int]
        The number of spectra and the number with a matching path.
    """
    with h5py.File(logits_path, "r") as f:
        attrs = dict(f.attrs)
        idx2aa = dict(zip(f["vocab_index"][:].tolist(), f["vocab_aa"].asstr()[:]))
        masses = dict(zip(f["vocab_aa"].asstr()[:], f["vocab_mass"][:]))
        decoder_kwargs = dict(
            idx2aa=idx2aa,
            aa_masses=masses,
            stop_token=int(attrs["stop_token"]),
            reverse=bool(attrs["reverse"]),
            precursor_mass_tol=(
                precursor_mass_tol
                if precursor_mass_tol is not None
                else float(attrs["precursor_mass_tol"])
            ),
            isotope_error_range=tuple(
                isotope_error_range
                if isotope_error_range is not None
                else attrs["isotope_error_range"]
            ),
            beam_size=beam_size,
            gap_token="X" if allow_gaps else None,
        )
        log_probs = f["log_probs"]
        gap_tok = next((t for t, aa in idx2aa.items() if aa == "X"), None)
        prec_mz = f["precursor_mz"][:]
        charge = f["precursor_charge"][:]
        files = f["spectrum_file"].asstr()[:]
        idxs = f["spectrum_index"].asstr()[:]
        n = len(prec_mz)

        writer = ms_io.MztabWriter(mztab_path)
        writer.set_ms_run(natsort.natsorted(set(files)))
        n_fit, chunk = 0, 4096
        _init_worker(decoder_kwargs)
        pool = (
            multiprocessing.Pool(n_workers, _init_worker, (decoder_kwargs,))
            if n_workers > 1
            else None
        )
        try:
            for start in range(0, n, chunk):
                lp = log_probs[start : start + chunk]
                jobs = [
                    (lp[k], prec_mz[start + k], charge[start + k])
                    for k in range(len(lp))
                ]
                results = (
                    pool.map(_decode_one, jobs, chunksize=16)
                    if pool is not None
                    else map(_decode_one, jobs)
                )
                for k, (path, fits) in enumerate(results):
                    i = start + k
                    n_fit += fits
                    if len(path) == 0:
                        continue
                    lp_i = lp[k].astype(np.float32)
                    aa_scores = np.exp(lp_i[np.arange(len(path)), path])
                    is_gap = np.array([idx2aa[t] == "X" for t in path])
                    if allow_gaps and gap_tok is not None:
                        # As the gap model's own predictions: residue scores
                        # renormalized over the non-gap tokens.
                        p_gap = np.exp(lp_i[np.arange(len(path)), gap_tok])
                        aa_scores = np.where(
                            is_gap,
                            aa_scores,
                            aa_scores / np.clip(1 - p_gap, 1e-10, None),
                        )
                    residues = [idx2aa[t] for t in path]
                    if decoder_kwargs["reverse"]:
                        residues, aa_scores = residues[::-1], aa_scores[::-1]
                        is_gap = is_gap[::-1]
                    aa_scores = np.clip(aa_scores, 1e-10, 1)
                    z = int(charge[i])
                    if is_gap.all():
                        peptide_score = 0.0
                    else:
                        peptide_score = float(
                            np.exp(np.mean(np.log(aa_scores[~is_gap])))
                        )
                    if not fits:
                        peptide_score -= 1
                    calc_mz = (
                        "null"
                        if is_gap.any()
                        else (sum(masses[aa] for aa in residues) + H2O) / z
                        + PROTON
                    )
                    writer.psms.append(
                        ms_io.PepSpecMatch(
                            sequence="".join(residues),
                            spectrum_id=(files[i], idxs[i]),
                            peptide_score=peptide_score,
                            charge=z,
                            calc_mz=calc_mz,
                            exp_mz=float(prec_mz[i]),
                            aa_scores=aa_scores.tolist(),
                        )
                    )
                logger.info("Decoded %d / %d spectra", min(start + chunk, n), n)
        finally:
            if pool is not None:
                pool.close()
    writer.save()
    return n, n_fit


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logits", help="A .logits.h5 file from save_logits")
    parser.add_argument("mztab", help="The output mzTab file")
    parser.add_argument("--beam-size", type=int, default=1000)
    parser.add_argument("--precursor-mass-tol", type=float)
    parser.add_argument("--isotope-error-range", type=int, nargs=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--allow-gaps",
        action="store_true",
        help="Allow gap tokens (unknown single residues) in the decoded "
        "paths, for models trained with the gap token",
    )
    args = parser.parse_args()
    n, n_fit = decode_logits_file(
        args.logits,
        args.mztab,
        args.beam_size,
        args.precursor_mass_tol,
        args.isotope_error_range,
        args.workers,
        args.allow_gaps,
    )
    logger.info(
        "%d spectra; %d (%.1f%%) with a precursor-matching path",
        n,
        n_fit,
        100 * n_fit / max(n, 1),
    )


if __name__ == "__main__":
    main()
