"""Tests for the non-autoregressive decoder and sequence tag training."""

import math

import numpy as np
import pytest
import torch

from casanovo.denovo.evaluate import (
    aa_match_positional,
    extract_tags,
    tag_match,
    tokenize_peptide,
)
from casanovo.denovo.model import GAP_TOKEN, Spec2Pep


def _small_model(**kwargs):
    params = dict(
        dim_model=32,
        n_head=2,
        dim_feedforward=32,
        n_layers=1,
        max_peptide_len=10,
        residues="massivekb",
        train_label_smoothing=0.0,
    )
    params.update(kwargs)
    return Spec2Pep(**params)


def _batch(peptides):
    spectra = torch.rand(len(peptides), 5, 2) * 100
    precursors = torch.tensor([[469.25364, 2.0, 235.63410]] * len(peptides))
    return spectra, precursors, peptides


@pytest.mark.parametrize("tag_loss", ["none", "abstention"])
def test_train_val_step(tag_loss):
    model = _small_model(tag_loss=tag_loss, calculate_precision=True)
    batch = _batch(["PEPK", "LESLIEK"])
    train_loss = model.training_step(batch)
    val_loss = model.validation_step(batch)
    assert train_loss > 0 and torch.isfinite(train_loss)
    assert val_loss > 0 and torch.isfinite(val_loss)
    train_loss.backward()
    assert model.decoder.slot_query.grad is not None


def test_gap_token_vocabulary():
    model = _small_model(tag_loss="abstention")
    assert GAP_TOKEN in model.decoder._aa2idx
    assert model.gap_idx == model.decoder._aa2idx[GAP_TOKEN]
    baseline = _small_model(tag_loss="none")
    assert baseline.gap_idx is None
    assert model.decoder.vocab_size == baseline.decoder.vocab_size + 1
    with pytest.raises(ValueError):
        _small_model(tag_loss="selective")


def test_decoder_full_attention():
    """Every slot must be able to influence every other slot."""
    model = _small_model().eval()
    spectra, precursors, _ = _batch(["PEPK"])
    memory, mem_mask = model.encoder(spectra)
    dec = model.decoder

    captured = {}
    # Perturb the input of slot j and check that the output of slot i < j
    # changes, which is impossible under a causal mask.
    handle = dec.pos_encoder.register_forward_hook(
        lambda m, i, o: o + captured.get("delta", 0)
    )
    try:
        base = dec(precursors, memory, mem_mask, 6)
        delta = torch.zeros(1, 7, dec.final.in_features)
        delta[0, 5] = 1.0  # Slot index 4 (position 0 is the precursor).
        captured["delta"] = delta
        perturbed = dec(precursors, memory, mem_mask, 6)
    finally:
        handle.remove()
    assert not torch.allclose(base[0, 0], perturbed[0, 0])
    assert base.shape == (1, 6, dec.vocab_size + 1)


def _logits_for(model, truth, residue_logit, gap_logit):
    """Logits that put `residue_logit` on the truth and `gap_logit` on X."""
    n_logits = model.decoder.vocab_size + 1
    logits = torch.zeros(*truth.shape, n_logits)
    logits.scatter_(2, truth.unsqueeze(-1), residue_logit)
    logits[..., model.gap_idx] = gap_logit
    return logits


def test_abstention_loss_values():
    model = _small_model(tag_loss="abstention", abstention_penalty=0.7)
    truth = model._tokenize_truth(["PEPK"])
    is_res = (truth != 0) & (truth != model.stop_token)
    is_stop = truth == model.stop_token

    # All gaps on residues, confident stop: loss = c per residue slot.
    logits = _logits_for(model, truth, residue_logit=0.0, gap_logit=60.0)
    logits[is_stop] = 0.0
    logits[is_stop.nonzero(as_tuple=True) + (model.stop_token,)] = 60.0
    loss, stats = model._compute_loss(logits, truth)
    n_res, n_valid = is_res.sum().item(), (truth != 0).sum().item()
    assert loss.item() == pytest.approx(0.7 * n_res / n_valid, abs=1e-4)
    assert stats["gap_rate"].item() == pytest.approx(1.0)

    # Perfect, confident predictions: loss ~ 0.
    logits = _logits_for(model, truth, residue_logit=60.0, gap_logit=-60.0)
    loss, stats = model._compute_loss(logits, truth)
    assert loss.item() == pytest.approx(0.0, abs=1e-4)
    assert stats["gap_rate"].item() == 0.0

    # Predicting a gap at the stop slot is penalized like a wrong token.
    logits = _logits_for(model, truth, residue_logit=60.0, gap_logit=-60.0)
    logits[is_stop.nonzero(as_tuple=True) + (model.gap_idx,)] = 120.0
    loss, _ = model._compute_loss(logits, truth)
    assert loss.item() > 10


def test_abstention_loss_renormalizes():
    """The residue term ignores the probability mass on the gap token."""
    model = _small_model(tag_loss="abstention", abstention_penalty=1.0)
    truth = model._tokenize_truth(["PEPK"])
    logits = torch.randn(*truth.shape, model.decoder.vocab_size + 1)
    is_res = (truth != 0) & (truth != model.stop_token)
    probs = torch.softmax(logits, -1)
    p_gap = probs[..., model.gap_idx]
    p_y = torch.gather(probs, 2, truth.unsqueeze(-1)).squeeze(-1) / (1 - p_gap)
    expected_res = (1 - p_gap) * -torch.log(p_y) + p_gap
    expected_stop = -torch.log(
        torch.gather(probs, 2, truth.unsqueeze(-1)).squeeze(-1)
    )
    expected = torch.where(is_res, expected_res, expected_stop)[truth != 0]
    loss, _ = model._compute_loss(logits, truth)
    assert loss.item() == pytest.approx(expected.mean().item(), rel=1e-5)


def test_gap_contiguity_discount():
    truth_seq = ["PEPTIDEK"]
    losses = []
    for lam in (0.0, 0.5, 1.0):
        model = _small_model(
            tag_loss="abstention", abstention_penalty=1.0, gap_contiguity=lam
        )
        truth = model._tokenize_truth(truth_seq)
        logits = _logits_for(model, truth, residue_logit=0.0, gap_logit=60.0)
        stop = truth == model.stop_token
        logits[stop] = 0.0
        logits[stop.nonzero(as_tuple=True) + (model.stop_token,)] = 60.0
        losses.append(model._compute_loss(logits, truth)[0].item())
    # All-gap: the first slot pays c, the following ones c * (1 - lambda).
    assert losses[0] > losses[1] > losses[2]
    n_res = 8
    assert losses[2] * (n_res + 1) == pytest.approx(1.0, abs=1e-4)


def test_predict_step_gapped_output():
    model = _small_model(tag_loss="abstention").eval()
    spectra, precursors, _ = _batch(["PEPK"])
    dec = model.decoder
    # Decoding order is C- to N-terminus: K, P, E, P, $ -> gap the "E".
    order = ["K", "P", GAP_TOKEN, "P", "$"]
    logits = torch.full((1, model.n_slots, dec.vocab_size + 1), -10.0)
    for i, aa in enumerate(order):
        logits[0, i, dec._aa2idx[aa]] = 10.0
    model._forward_step = lambda *args: logits
    batch = (spectra, precursors, [("file.mgf", "index=0")])
    (pred,) = model.predict_step(batch)
    _, charge, _, peptide, pep_score, aa_scores, calc_mz = pred
    assert peptide == "PXPK"
    assert len(aa_scores) == 4
    assert math.isnan(calc_mz)
    assert 0 < pep_score <= 1
    assert [t for t, _, _ in extract_tags(peptide, aa_scores)] == ["P", "PK"]

    # Ungapped peptides get a calculated m/z.
    logits[0, 2] = -10.0
    logits[0, 2, dec._aa2idx["E"]] = 10.0
    (pred,) = model.predict_step(batch)
    assert pred[3] == "PEPK"
    assert pred[6] == pytest.approx(model.peptide_mass_calculator.mass("PEPK", 2))


def test_tokenize_peptide():
    assert tokenize_peptide("+43.006-17.027PEM+15.995XC+57.021K") == [
        "+43.006-17.027",
        "P",
        "E",
        "M+15.995",
        "X",
        "C+57.021",
        "K",
    ]


def test_extract_tags():
    tags = extract_tags("PEXXTIDEK", [0.9, 0.8, 0.1, 0.2, 1, 1, 1, 1, 1])
    assert [(t, s) for t, s, _ in tags] == [("PE", 0), ("TIDEK", 4)]
    assert tags[0][2] == pytest.approx(np.sqrt(0.72))
    assert tags[1][2] == pytest.approx(1.0)
    tags = extract_tags("PEXXTIDEK", [1] * 9, min_tag_len=3)
    assert [t for t, _, _ in tags] == ["TIDEK"]
    assert extract_tags("XXX", [0.5] * 3) == []
    with pytest.raises(ValueError):
        extract_tags("PEP", [1.0])


def test_tag_match():
    assert tag_match("PTIDE", "PEPTLDEK")
    assert tag_match("PEPTIDEK", "PEPTIDEK")
    assert not tag_match("PTEDI", "PEPTIDEK")
    # Token-level: a modified residue does not match the unmodified one.
    assert not tag_match("M", "PEM+15.995K")
    assert tag_match("M+15.995K", "PEM+15.995K")
    assert not tag_match("", "PEPK")


def test_aa_match_positional():
    matches, pep = aa_match_positional("PEPTIDEK", "PEPTLDEK")
    assert matches.all() and pep
    matches, pep = aa_match_positional("PEPTIDEK", "PXPTIDEK")
    assert matches.tolist() == [True, False] + [True] * 6 and not pep
    # Shorter prediction aligned from the C-terminus.
    matches, pep = aa_match_positional("PEPTIDEK", "TIDEK")
    assert matches.all() and not pep
    matches, _ = aa_match_positional("PEPTIDEK", "TIDEK", from_c_term=False)
    assert not matches.all()


def test_adaptive_abstention_c():
    model = _small_model(
        tag_loss="abstention",
        abstention_penalty=123.0,
        abstention_quantile=0.9,
        abstention_update_interval=3,
        abstention_quantile_of="realized",
    )
    truth = model._tokenize_truth(["PEPTIDEK", "LESLIEK", "AAAAGGGGK"])
    is_res = (truth != 0) & (truth != model.stop_token)

    def residue_ce(logits):
        logits_ng = logits.index_select(-1, model._non_gap_idx)
        truth_ng = truth - (truth > model.gap_idx).long()
        ce = torch.nn.functional.cross_entropy(
            logits_ng.transpose(1, 2), truth_ng, ignore_index=0,
            reduction="none",
        )
        return ce[is_res]

    torch.manual_seed(0)
    n_logits = model.decoder.vocab_size + 1
    batches = [torch.randn(*truth.shape, n_logits) * 3 for _ in range(4)]
    quantiles = [torch.quantile(residue_ce(b), 0.9).item() for b in batches]

    # Validation does not update c.
    model._compute_loss(batches[0], truth, update_c=False)
    assert model.abstention_c.item() == 123.0
    assert not model.abstention_c_initialized

    # The first training batch initializes c to its 90th percentile, so
    # ~10% of residues have a loss above c.
    _, stats = model._compute_loss(batches[0], truth, update_c=True)
    assert model.abstention_c.item() == pytest.approx(quantiles[0], rel=1e-5)
    assert stats["abstention_c"].item() == pytest.approx(quantiles[0], rel=1e-5)
    frac_above = (residue_ce(batches[0]) > model.abstention_c).float().mean()
    assert frac_above.item() == pytest.approx(0.1, abs=0.07)

    # c stays fixed until `abstention_update_interval` batches accumulate,
    # then becomes their mean quantile.
    model._compute_loss(batches[1], truth, update_c=True)
    model._compute_loss(batches[2], truth, update_c=True)
    assert model.abstention_c.item() == pytest.approx(quantiles[0], rel=1e-5)
    model._compute_loss(batches[3], truth, update_c=True)
    assert model.abstention_c.item() == pytest.approx(
        np.mean(quantiles[1:4]), rel=1e-5
    )

    # The loss uses the adaptive c, not abstention_penalty.
    logits = _logits_for(model, truth, residue_logit=0.0, gap_logit=60.0)
    stop = truth == model.stop_token
    logits[stop] = 0.0
    logits[stop.nonzero(as_tuple=True) + (model.stop_token,)] = 60.0
    loss, _ = model._compute_loss(logits, truth)
    n_valid = (truth != 0).sum().item()
    assert loss.item() == pytest.approx(
        model.abstention_c.item() * is_res.sum().item() / n_valid, rel=1e-4
    )

    # c is saved in the state dict.
    assert "abstention_c" in model.state_dict()


def test_adaptive_abstention_c_validation():
    with pytest.raises(ValueError):
        _small_model(tag_loss="abstention", abstention_quantile=1.5)
    with pytest.raises(ValueError):
        _small_model(
            tag_loss="abstention",
            abstention_quantile=0.9,
            abstention_update_interval=0,
        )


def test_adaptive_abstention_c_expected():
    """c is the 90th percentile of the model's per-residue entropy."""
    model = _small_model(
        tag_loss="abstention",
        abstention_quantile=0.9,
        abstention_update_interval=1,
    )
    assert model.abstention_quantile_of == "expected"
    truth = model._tokenize_truth(["PEPTIDEK", "LESLIEK", "AAAAGGGGK"])
    is_res = (truth != 0) & (truth != model.stop_token)
    torch.manual_seed(0)
    logits = torch.randn(*truth.shape, model.decoder.vocab_size + 1) * 3
    log_q = torch.log_softmax(logits.index_select(-1, model._non_gap_idx), -1)
    entropy = -(log_q.exp() * log_q).sum(-1)[is_res]
    model._compute_loss(logits, truth, update_c=True)
    assert model.abstention_c.item() == pytest.approx(
        torch.quantile(entropy, 0.9).item(), rel=1e-5
    )
    # ~10% of residues have an expected loss above c, so abstaining pays off
    # for them: d(loss)/d(p_gap) = c - E[CE] < 0.
    frac = (entropy > model.abstention_c).float().mean().item()
    assert frac == pytest.approx(0.1, abs=0.07)
    with pytest.raises(ValueError):
        _small_model(tag_loss="abstention", abstention_quantile_of="bogus")
