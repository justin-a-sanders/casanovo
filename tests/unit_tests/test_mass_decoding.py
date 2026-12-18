"""Tests for precursor mass-constrained decoding."""

import itertools

import h5py
import numpy as np
import pytest
import torch

from casanovo.denovo.mass_decoding import (
    H2O,
    PROTON,
    MassDecoder,
    decode_logits_file,
)
from casanovo.denovo.model import Spec2Pep

MASSES = {"G": 57.021464, "A": 71.037114, "S": 87.032028, "P": 97.052764,
          "K": 128.094963, "Q": 128.058578, "+42.011": 42.010565}
IDX2AA = {1: "G", 2: "A", 3: "S", 4: "P", 5: "K", 6: "Q", 7: "+42.011", 8: "$"}
STOP = 8


def _mz(residues, charge=2):
    return (sum(MASSES[r] for r in residues) + H2O) / charge + PROTON


def _brute_force(log_probs, precursor_mz, charge, decoder):
    """Best mass-matching path by exhaustive enumeration."""
    n_slots = log_probs.shape[0]
    res = [i for i, aa in IDX2AA.items() if aa not in ("$", "+42.011")]
    best, best_path = -np.inf, None
    for length in range(1, n_slots):
        for path in itertools.product(res, repeat=length):
            for nterm in ([], [7]):
                full = list(path) + nterm
                if len(full) >= n_slots:
                    continue
                mass = np.array([sum(MASSES[IDX2AA[t]] for t in full)])
                if not decoder._fits(mass, precursor_mz, charge)[0]:
                    continue
                score = sum(log_probs[i, t] for i, t in enumerate(full))
                score += log_probs[len(full), STOP]
                if score > best:
                    best, best_path = score, full
    return best_path, best


@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n_slots = 6
    logits = rng.normal(size=(n_slots, 9)) * 2
    logits[:, 0] = -20
    log_probs = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    decoder = MassDecoder(IDX2AA, MASSES, STOP, beam_size=10_000)
    target = ["A", "S", "K", "P"] if seed % 2 else ["G", "Q", "+42.011"]
    precursor_mz = _mz(target)
    path, score = decoder.decode(log_probs, precursor_mz, 2)
    bf_path, bf_score = _brute_force(log_probs, precursor_mz, 2, decoder)
    assert score == pytest.approx(bf_score)
    assert sum(MASSES[IDX2AA[t]] for t in path) == pytest.approx(
        sum(MASSES[IDX2AA[t]] for t in bf_path), abs=1e-3
    )


def test_prefers_mass_matching_path_over_greedy():
    # Greedy picks K at slot 1 (A, K, $), but the precursor is A + Q.
    lp = np.full((4, 9), -10.0)
    lp[0, 2] = -0.1  # A
    lp[1, 5], lp[1, 6] = -0.2, -1.5  # K (greedy) vs Q
    lp[2, STOP] = -0.1
    decoder = MassDecoder(IDX2AA, MASSES, STOP, precursor_mass_tol=20)
    path, score = decoder.decode(lp, _mz(["A", "Q"]), 2)
    assert [IDX2AA[t] for t in path] == ["A", "Q"]
    assert score == pytest.approx(-0.1 - 1.5 - 0.1)
    # The greedy path itself is returned when it matches.
    path, _ = decoder.decode(lp, _mz(["A", "K"]), 2)
    assert [IDX2AA[t] for t in path] == ["A", "K"]


def test_nterm_mod_only_at_nterminus():
    lp = np.full((5, 9), -5.0)
    lp[:, 7] = -0.01  # N-terminal mod is very likely everywhere.
    decoder = MassDecoder(IDX2AA, MASSES, STOP, beam_size=10_000)
    path, _ = decoder.decode(lp, _mz(["G", "A", "+42.011"]), 2)
    tokens = [IDX2AA[t] for t in path]
    assert tokens.count("+42.011") == 1 and tokens[-1] == "+42.011"


def test_isotope_error_and_no_match():
    lp = np.log(np.full((4, 9), 1 / 9))
    decoder = MassDecoder(IDX2AA, MASSES, STOP, isotope_error_range=(0, 1))
    mz_iso1 = _mz(["A", "K"]) + 1.00335 / 2
    path, _ = decoder.decode(lp, mz_iso1, 2)
    assert sum(MASSES[IDX2AA[t]] for t in path) == pytest.approx(
        MASSES["A"] + MASSES["K"], abs=0.05
    )
    assert decoder.decode(lp, 10.0, 2) is None


def test_save_logits_and_decode_file(tmp_path):
    from casanovo.data import ms_io

    model = Spec2Pep(
        dim_model=32, n_head=2, dim_feedforward=32, n_layers=1,
        max_peptide_len=10, residues="massivekb", save_logits=True,
    ).eval()
    model.out_writer = ms_io.MztabWriter(str(tmp_path / "pred.mztab"))
    dec = model.decoder
    # Greedy: K, K, $ (reversed: "KK"), but the precursor is that of "KQ".
    logits = torch.full((1, model.n_slots, dec.vocab_size + 1), -10.0)
    logits[0, 0, dec._aa2idx["Q"]] = 5.0
    logits[0, 1, dec._aa2idx["K"]] = 8.0
    logits[0, 1, dec._aa2idx["Q"]] = 6.0
    logits[0, 2, dec._aa2idx["$"]] = 8.0
    logits[0, 0, dec._aa2idx["K"]] = 6.0
    model._forward_step = lambda *args: logits
    mass_kq = model.peptide_mass_calculator.mass("KQ", 2)
    precursors = torch.tensor([[0.0, 2.0, mass_kq]])
    spectra = torch.zeros(1, 5, 2)
    (pred,) = model.predict_step(
        (spectra, precursors, [("file.mgf", "index=0")])
    )
    model.on_predict_end()
    assert pred[3] == "KK"  # Greedy.

    h5 = tmp_path / "pred.logits.h5"
    with h5py.File(h5) as f:
        assert f["log_probs"].shape == (1, model.n_slots, dec.vocab_size + 1)
        assert f["spectrum_index"].asstr()[0] == "index=0"
    out = tmp_path / "mass.mztab"
    model.out_writer.set_ms_run(["file.mgf"])
    n, n_fit = decode_logits_file(str(h5), str(out))
    assert (n, n_fit) == (1, 1)
    rows = [l.split("\t") for l in open(out) if l.startswith("PSM")]
    assert rows[0][1] == "KQ"
    assert float(rows[0][8]) > 0


def test_gaps_allowed():
    """A gap can stand in for any single residue in the mass constraint."""
    idx2aa = {**IDX2AA, 9: "X"}
    masses = {**MASSES, "X": 0.0}
    lp = np.full((4, 10), -10.0)
    lp[0, 2] = -0.1  # A
    lp[1, 9] = -0.2  # Gap is most likely at slot 1.
    lp[1, 5] = -3.0  # K
    lp[2, STOP] = -0.1
    precursor_mz = _mz(["A", "K"])
    no_gaps = MassDecoder(idx2aa, masses, STOP)
    path, _ = no_gaps.decode(lp, precursor_mz, 2)
    assert [idx2aa[t] for t in path] == ["A", "K"]
    gaps = MassDecoder(idx2aa, masses, STOP, gap_token="X")
    path, score = gaps.decode(lp, precursor_mz, 2)
    assert [idx2aa[t] for t in path] == ["A", "X"]
    assert score == pytest.approx(-0.4)
    # A gap can't explain a mass outside the single-residue mass range.
    too_heavy = _mz(["A", "K", "K"])
    path, _ = gaps.decode(lp, too_heavy, 2)
    assert path.count(9) <= 2
    assert decoder_mass_ok(gaps, path, idx2aa, masses, too_heavy)


def decoder_mass_ok(decoder, path, idx2aa, masses, precursor_mz):
    known = sum(masses[idx2aa[t]] for t in path if idx2aa[t] != "X")
    n_gaps = sum(idx2aa[t] == "X" for t in path)
    return bool(decoder._fits(np.array([known]), precursor_mz, 2,
                              np.array([n_gaps]))[0])
