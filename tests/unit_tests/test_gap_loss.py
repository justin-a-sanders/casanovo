"""Tests for sequence tag (gap token) training of the autoregressive model."""

import unittest.mock

import depthcharge.tokenizers.peptides
import pytest
import torch

from casanovo.denovo.model import GAP_TOKEN, Spec2Pep


def _tokenizer(gap=True):
    residues = {GAP_TOKEN: 0.0} if gap else None
    return depthcharge.tokenizers.peptides.MskbPeptideTokenizer(
        residues=residues, reverse=True, replace_isoleucine_with_leucine=True
    )


def _model(**kwargs):
    params = dict(
        dim_model=32, n_head=2, dim_feedforward=32, n_layers=1,
        n_beams=1, min_peptide_len=1, tokenizer=_tokenizer(),
        tag_loss="abstention", train_label_smoothing=0.0,
    )
    params.update(kwargs)
    return Spec2Pep(**params)


def _batch(model, peptides=("PEPK", "LESLIEK")):
    n = len(peptides)
    return {
        "mz_array": torch.rand(n, 5) * 500,
        "intensity_array": torch.rand(n, 5),
        "precursor_mz": torch.full((n,), 235.6341),
        "precursor_charge": torch.full((n,), 2),
        "seq": model.tokenizer.tokenize(list(peptides), add_stop=True),
    }


def test_requires_gap_token():
    with pytest.raises(ValueError):
        _model(tokenizer=_tokenizer(gap=False))
    model = Spec2Pep(tokenizer=_tokenizer(gap=False))
    assert model.tag_loss == "none" and model.gap_idx is None


@pytest.mark.parametrize("quantile", [None, 0.9])
def test_train_val_step(quantile):
    model = _model(abstention_quantile=quantile)
    batch = _batch(model)
    loss = model.training_step(batch)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    with unittest.mock.patch.object(model, "log"):
        val_loss = model.validation_step(_batch(model), 0)
    assert torch.isfinite(val_loss)
    if quantile is not None:
        assert bool(model.abstention_c_initialized)


def _logits(model, truth, residue_logit, gap_logit):
    logits = torch.zeros(*truth.shape, model.vocab_size)
    logits.scatter_(2, truth.unsqueeze(-1), residue_logit)
    logits[..., model.gap_idx] = gap_logit
    return logits


def test_abstention_loss_values():
    model = _model(abstention_penalty=0.7, gap_contiguity=0.0)
    truth = _batch(model, ["PEPK"])["seq"]
    is_res = (truth != 0) & (truth != model.stop_token)
    stop = truth == model.stop_token
    # All gaps, confident stop: c per residue position.
    logits = _logits(model, truth, 0.0, 60.0)
    logits[stop] = 0.0
    logits[stop.nonzero(as_tuple=True) + (model.stop_token,)] = 60.0
    loss, stats = model._compute_abstention_loss(logits, truth)
    n_valid = (truth != 0).sum().item()
    assert loss.item() == pytest.approx(0.7 * is_res.sum().item() / n_valid, abs=1e-4)
    assert stats["gap_rate"].item() == pytest.approx(1.0)
    # Perfect predictions: ~0 loss.
    loss, _ = model._compute_abstention_loss(
        _logits(model, truth, 60.0, -60.0), truth
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-4)
    # A gap at the stop position is penalized.
    logits = _logits(model, truth, 60.0, -60.0)
    logits[stop.nonzero(as_tuple=True) + (model.gap_idx,)] = 120.0
    assert model._compute_abstention_loss(logits, truth)[0].item() > 10


def test_contiguity_discount():
    losses = []
    for lam in (0.0, 1.0):
        model = _model(abstention_penalty=1.0, gap_contiguity=lam)
        truth = _batch(model, ["PEPTIDEK"])["seq"]
        stop = truth == model.stop_token
        logits = _logits(model, truth, 0.0, 60.0)
        logits[stop] = 0.0
        logits[stop.nonzero(as_tuple=True) + (model.stop_token,)] = 60.0
        losses.append(model._compute_abstention_loss(logits, truth)[0].item())
    # lambda = 1: only the first gap of the run is paid for.
    assert losses[0] == pytest.approx(8 / 9, abs=1e-4)
    assert losses[1] == pytest.approx(1 / 9, abs=1e-4)


def test_self_conditioning_feeds_gaps_back():
    model = _model(gap_self_conditioning=True)
    batch = _batch(model, ["PEPTIDEK"])
    truth = batch["seq"]
    calls = []
    real_forward = model.decoder.forward

    def fake_decoder(tokens, **kwargs):
        calls.append(tokens.clone())
        out = real_forward(tokens=tokens, **kwargs)
        if len(calls) == 1:
            # First pass: the model abstains at the 2nd and 3rd positions.
            out = out.detach().clone()
            out[:, 1:3, model.gap_idx] = 1e3
        return out

    with unittest.mock.patch.object(model.decoder, "forward", fake_decoder):
        model._abstention_step(batch, train=True)
    assert len(calls) == 2
    assert torch.equal(calls[0], truth)
    expected = truth.clone()
    expected[:, 1:3] = model.gap_idx
    assert torch.equal(calls[1], expected)


def test_random_gap_inputs():
    model = _model(gap_self_conditioning=False, gap_input_rate=0.5)
    batch = _batch(model, ["PEPTIDEKPEPTIDEK"] * 8)
    _, stats, _ = model._abstention_step(batch, train=True)
    assert 0.2 < stats["gap_input_rate"].item() < 0.8
    _, stats, _ = model._abstention_step(batch, train=False)
    assert stats["gap_input_rate"].item() == 0.0


def test_adaptive_c_expected():
    model = _model(abstention_quantile=0.9, abstention_update_interval=1)
    truth = _batch(model, ["PEPTIDEK", "LESLIEK", "AAGGK"])["seq"]
    is_res = (truth != 0) & (truth != model.stop_token)
    torch.manual_seed(0)
    logits = torch.randn(*truth.shape, model.vocab_size) * 3
    log_q = torch.log_softmax(logits.index_select(-1, model._non_gap_idx), -1)
    entropy = -(log_q.exp() * log_q).sum(-1)[is_res]
    model._compute_abstention_loss(logits, truth, update_c=True)
    assert model.abstention_c.item() == pytest.approx(
        torch.quantile(entropy, 0.9).item(), rel=1e-5
    )


def test_beam_search_can_output_gaps():
    model = _model().eval()
    batch = _batch(model, ["PEPK"])
    real_forward = model.decoder.forward

    def gappy_decoder(tokens, **kwargs):
        out = real_forward(tokens=tokens, **kwargs).clone()
        step = tokens.shape[1]
        if step == 0:
            out[:, -1, :] = -1e3
            out[:, -1, model.gap_idx] = 1e3
        elif step >= 4:
            out[:, -1, :] = -1e3
            out[:, -1, model.stop_token] = 1e3
        return out

    with unittest.mock.patch.object(model.decoder, "forward", gappy_decoder):
        with torch.no_grad():
            (preds,) = model.forward(batch)
    (_, aa_scores, peptide), = preds
    assert GAP_TOKEN in peptide
    assert len(aa_scores) == len(model.tokenizer.split(peptide))
