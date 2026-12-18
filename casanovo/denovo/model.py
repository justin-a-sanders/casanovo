"""A de novo peptide sequencing model."""
import csv
import os
import collections
import heapq
import itertools
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import re

import depthcharge.masses
import einops
import torch
import numpy as np
import lightning.pytorch as pl
from torch.utils.tensorboard import SummaryWriter
from depthcharge.components import ModelMixin, PeptideDecoder, SpectrumEncoder

from . import evaluate
from .. import config
from ..data import ms_io

logger = logging.getLogger("casanovo")


GAP_TOKEN = "X"
TAG_LOSSES = ("none", "abstention")


class FullAttentionDecoder(PeptideDecoder):
    """
    A non-autoregressive peptide decoder.

    All residue slots are predicted in a single forward pass. The
    decoder input is the precursor embedding followed by ``n_slots``
    copies of a learned query vector (plus positional encodings), and
    every slot attends to every other slot (no causal mask).

    Note that depthcharge's ``PeptideDecoder.forward`` calls the
    module-level ``generate_tgt_mask`` function and derives the padding
    mask from all-zero embeddings, so it cannot be reused for full
    self-attention over placeholder inputs; ``forward`` is therefore
    reimplemented here.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dim_model = self.final.in_features
        self.slot_query = torch.nn.Parameter(
            torch.randn(1, 1, dim_model) * 0.02
        )

    def forward(
        self,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        n_slots: int,
    ) -> torch.Tensor:
        """
        Predict the token at every residue slot.

        Parameters
        ----------
        precursors : torch.Tensor of shape (n_spectra, 3)
            The precursor mass (axis 0) and charge (axis 1).
        memory : torch.Tensor of shape (n_spectra, n_peaks, dim_model)
            The spectrum encoder output.
        memory_key_padding_mask : torch.Tensor of shape (n_spectra, n_peaks)
            The padding mask of ``memory``.
        n_slots : int
            The number of residue slots to predict.

        Returns
        -------
        torch.Tensor of shape (n_spectra, n_slots, vocab_size + 1)
            The raw logits for each slot, in decoding order (C- to
            N-terminus if ``self.reverse``).
        """
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        prec = masses + charges[:, None, :]
        slots = self.slot_query.expand(prec.shape[0], n_slots, -1)
        tgt = self.pos_encoder(torch.cat([prec, slots], dim=1))
        hidden = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask.to(tgt.device),
        )
        # Drop the precursor position.
        return self.final(hidden[:, 1:, :])


class Spec2Pep(pl.LightningModule, ModelMixin):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must
        be divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the
        transformer model.
    n_layers : int
        The number of transformer layers.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The
        remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value. If ``None``, the intensity will be
        projected up to ``dim_model`` using a linear layer, then summed
        with the m/z encoding for each peak.
    max_peptide_len : int
        The maximum peptide length to decode.
    residues : Union[Dict[str, float], str]
        The amino acid dictionary and their masses. By default
        ("canonical) this is only the 20 canonical amino acids, with
        cysteine carbamidomethylated. If "massivekb", this dictionary
        will include the modifications found in MassIVE-KB.
        Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for
        correct predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a
        non-monoisotopic peak for fragmentation by not penalizing
        predicted precursor m/z's that fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    top_match : int
        Number of PSMs to return for each spectrum.
    n_log : int
        The number of epochs to wait between logging messages.
    tb_summarywriter : Optional[Path]
        Folder path to record performance metrics during training. If
        ``None``, don't use a ``SummaryWriter``.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning
        rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the
        learning rate.
    out_writer : Optional[ms_io.MztabWriter]
        The output writer for the prediction results.
    calculate_precision : bool
        Calculate the validation set precision during training.
        This is expensive.
    tag_loss : str
        The training objective. "none": standard cross-entropy over all
        slots. "abstention": add a gap token ("X") that the model can
        predict instead of a residue at a fixed cost (risk with
        abstention), so it learns to predict sequence tags directly.
    abstention_penalty : float
        The cost ``c`` of predicting a gap instead of a residue. If
        ``abstention_quantile`` is set, this is ignored and ``c`` is set
        dynamically.
    abstention_quantile : Optional[float]
        If set, ``c`` is periodically updated to this quantile of the
        per-residue training loss (e.g. 0.9: abstaining only pays off for
        the 10% of residues with the highest loss). ``c`` is initialized
        from the first training batch.
    abstention_quantile_of : str
        The per-residue loss whose quantile sets ``c``. "expected": the
        model's expected cross-entropy, i.e. the entropy of its non-gap
        distribution. Because abstaining pays off when the expected loss
        exceeds ``c``, this makes the model abstain on roughly the
        corresponding fraction of residues it is least certain about.
        "realized": the cross-entropy of the true residue. Its upper tail
        is dominated by confidently wrong predictions, which the model
        cannot anticipate, so this yields almost no gaps in practice.
    abstention_update_interval : int
        The number of training steps between updates of ``c``. Each update
        sets ``c`` to the mean of the per-batch quantiles since the last
        update, averaged over all devices.
    gap_contiguity : float
        ``lambda`` in [0, 1]: the gap cost at slot i is reduced to
        ``c * (1 - lambda * p_gap[i - 1])`` to favor contiguous gaps.
    gap_contiguity_detach : bool
        Stop gradients through ``p_gap[i - 1]`` in the contiguity term.
    save_logits : bool
        During prediction, save the full matrix of per-slot token
        log-probabilities of every spectrum to ``<output>.logits.h5`` (next
        to the mzTab file), e.g. for precursor mass-constrained decoding
        with ``casanovo.denovo.mass_decoding``.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        dropout: float = 0.0,
        dim_intensity: Optional[int] = None,
        max_peptide_len: int = 100,
        residues: Union[Dict[str, float], str] = "canonical",
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_match: int = 1,
        n_log: int = 10,
        tb_summarywriter: Optional[Path] = None,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        out_writer: Optional[ms_io.MztabWriter] = None,
        calculate_precision: bool = False,
        tag_loss: str = "none",
        abstention_penalty: float = 1.0,
        abstention_quantile: Optional[float] = None,
        abstention_update_interval: int = 100,
        abstention_quantile_of: str = "expected",
        gap_contiguity: float = 0.0,
        gap_contiguity_detach: bool = True,
        save_logits: bool = False,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        if tag_loss not in TAG_LOSSES:
            raise ValueError(
                f"Unknown tag_loss '{tag_loss}'; expected one of {TAG_LOSSES}"
            )
        if not 0 <= gap_contiguity <= 1:
            raise ValueError("gap_contiguity must be in [0, 1]")
        self.tag_loss = tag_loss
        if abstention_quantile is not None and not 0 < abstention_quantile < 1:
            raise ValueError("abstention_quantile must be in (0, 1)")
        if abstention_update_interval < 1:
            raise ValueError("abstention_update_interval must be >= 1")
        if abstention_quantile_of not in ("expected", "realized"):
            raise ValueError(
                "abstention_quantile_of must be 'expected' or 'realized'"
            )
        self.abstention_quantile_of = abstention_quantile_of
        self.abstention_penalty = abstention_penalty
        self.abstention_quantile = abstention_quantile
        self.abstention_update_interval = abstention_update_interval
        self.gap_contiguity = gap_contiguity
        self.gap_contiguity_detach = gap_contiguity_detach
        if tag_loss == "abstention":
            # Copy the residue dictionary (depthcharge mutates its class
            # level dictionaries) and add the gap token.
            residues = dict(depthcharge.masses.PeptideMass(residues).masses)
            if GAP_TOKEN in residues:
                raise ValueError(
                    f"The residue vocabulary already contains the gap token "
                    f"'{GAP_TOKEN}'"
                )
            residues[GAP_TOKEN] = 0.0

        # Build the model.
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = FullAttentionDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            residues=residues,
            max_charge=max_charge,
        )
        self.softmax = torch.nn.Softmax(2)
        self.celoss = torch.nn.CrossEntropyLoss(
            ignore_index=0, label_smoothing=train_label_smoothing
        )
        self.val_celoss = torch.nn.CrossEntropyLoss(ignore_index=0)
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        # `kwargs` will contain additional arguments as well as
        # unrecognized arguments, including deprecated ones. Remove the
        # deprecated ones.
        for k in config._config_deprecated:
            kwargs.pop(k, None)
            warnings.warn(
                f"Deprecated hyperparameter '{k}' removed from the model.",
                DeprecationWarning,
            )
        self.opt_kwargs = kwargs

        # Data properties.
        self.max_peptide_len = max_peptide_len
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.n_beams = n_beams
        self.top_match = top_match
        self.peptide_mass_calculator = depthcharge.masses.PeptideMass(
            self.residues
        )
        self.stop_token = self.decoder._aa2idx["$"]
        self.gap_idx = self.decoder._aa2idx.get(GAP_TOKEN)
        if tag_loss == "abstention":
            n_logits = self.decoder.vocab_size + 1
            self.register_buffer(
                "_non_gap_idx",
                torch.tensor(
                    [i for i in range(n_logits) if i != self.gap_idx]
                ),
                persistent=False,
            )
            # The current (possibly adaptive) gap cost. Stored as buffers so
            # that it is saved in, and restored from, checkpoints.
            self.register_buffer(
                "abstention_c", torch.tensor(float(abstention_penalty))
            )
            self.register_buffer("abstention_c_initialized", torch.tensor(False))
            self._c_quantile_sum, self._c_quantile_n = 0.0, 0
        self.train_label_smoothing = train_label_smoothing
        self.save_logits = save_logits
        self._logits_file = None

        # Logging.
        self.calculate_precision = calculate_precision
        self.n_log = n_log
        self._history = []
        if tb_summarywriter is not None:
            self.tb_summarywriter = SummaryWriter(str(tb_summarywriter))
        else:
            self.tb_summarywriter = None

        # Output writer during predicting.
        self.out_writer: None

    @property
    def n_slots(self) -> int:
        """The number of decoder slots (residues plus the stop token)."""
        return self.max_peptide_len + 1

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
    ) -> torch.Tensor:
        """
        The non-autoregressive forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the
            peaks in the MS/MS spectrum, and axis 2 is essentially a
            2-tuple specifying the m/z-intensity pair for each peak.
            These should be zero-padded, such that all the spectra in
            the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge
            (axis 1), and precursor m/z (axis 2) of each MS/MS spectrum.

        Returns
        -------
        logits : torch.Tensor of shape (n_spectra, n_slots, vocab_size + 1)
            The raw logits for each slot, in decoding order.
        """
        return self.decoder(precursors, *self.encoder(spectra), self.n_slots)

    def _tokenize_truth(self, sequences: List[str]) -> torch.Tensor:
        """
        Tokenize label peptides into slot targets.

        Returns
        -------
        torch.Tensor of shape (n_spectra, n_slots)
            The token of each slot in decoding order (residues followed by
            the stop token), padded with 0 (ignored by the loss).
            Peptides longer than ``max_peptide_len`` are truncated.
        """
        truth = torch.zeros(
            (len(sequences), self.n_slots),
            dtype=torch.long,
            device=self.device,
        )
        for i, seq in enumerate(sequences):
            tokens = self.decoder.tokenize(seq)[: self.n_slots]
            truth[i, : len(tokens)] = tokens
        return truth

    def _compute_loss(
        self,
        logits: torch.Tensor,
        truth: torch.Tensor,
        label_smoothing: float = 0.0,
        update_c: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the training objective.

        For ``tag_loss="none"`` this is the cross-entropy over all
        non-padding slots. For ``tag_loss="abstention"`` the loss at each
        residue slot i is

            (1 - p_X) * -ln(p_y) + c_i * p_X,
            c_i = c * (1 - lambda * p_X[i - 1]),

        where p_X is the softmax probability of the gap token and p_y is
        the probability of the true residue renormalized over the
        non-gap tokens, p(y) / (1 - p_X). The stop slot uses the plain
        cross-entropy over the full vocabulary, so the model cannot
        abstain from predicting the peptide end. With
        ``abstention_quantile``, c tracks that quantile of the per-residue
        expected (or realized) cross-entropy, so the model only benefits
        from abstaining on the corresponding fraction of residues.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_slots, n_logits)
            The raw decoder output.
        truth : torch.Tensor of shape (n_spectra, n_slots)
            The slot targets (0 = padding).
        label_smoothing : float
            The label smoothing factor.
        update_c : bool
            Update the adaptive gap cost from this batch (training only).

        Returns
        -------
        loss : torch.Tensor
            The mean loss over non-padding slots.
        stats : Dict[str, torch.Tensor]
            Detached diagnostics (gap probability and rate on residue
            slots, and the cross-entropy part of the loss).
        """
        valid = truth != 0
        n_valid = valid.sum().clamp(min=1)
        # (n_spectra, n_slots) cross-entropy over the full vocabulary.
        ce_full = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2),
            truth,
            ignore_index=0,
            label_smoothing=label_smoothing,
            reduction="none",
        )
        if self.tag_loss == "none":
            return ce_full.sum() / n_valid, {}

        is_res = valid & (truth != self.stop_token)
        # Cross-entropy renormalized over the non-gap tokens.
        logits_ng = logits.index_select(-1, self._non_gap_idx)
        truth_ng = truth - (truth > self.gap_idx).long()
        ce_ng = torch.nn.functional.cross_entropy(
            logits_ng.transpose(1, 2),
            truth_ng,
            ignore_index=0,
            label_smoothing=label_smoothing,
            reduction="none",
        )
        p_gap = torch.softmax(logits, dim=-1)[..., self.gap_idx]
        p_prev = torch.nn.functional.pad(p_gap[:, :-1], (1, 0))
        if self.gap_contiguity_detach:
            p_prev = p_prev.detach()
        if self.abstention_quantile is None:
            c = self.abstention_penalty
        else:
            if update_c:
                with torch.no_grad():
                    if self.abstention_quantile_of == "expected":
                        log_q = torch.log_softmax(logits_ng, dim=-1)
                        res_loss_c = -(log_q.exp() * log_q).sum(dim=-1)
                    else:
                        res_loss_c = ce_ng
                self._update_abstention_c(res_loss_c[is_res])
            c = self.abstention_c
        cost = c * (1 - self.gap_contiguity * p_prev)
        res_loss = (1 - p_gap) * ce_ng + cost * p_gap
        per_slot = torch.where(is_res, res_loss, ce_full)
        loss = per_slot[valid].sum() / n_valid

        with torch.no_grad():
            n_res = is_res.sum().clamp(min=1)
            stats = dict(
                p_gap=p_gap[is_res].sum() / n_res,
                gap_rate=(logits.argmax(-1) == self.gap_idx)[is_res].sum()
                / n_res,
                ce=((1 - p_gap) * ce_ng)[is_res].sum() / n_res,
                abstention_c=torch.as_tensor(c, dtype=torch.float),
            )
        return loss, stats

    def _update_abstention_c(self, ce_res: torch.Tensor) -> None:
        """
        Update the adaptive gap cost from a batch of residue losses.

        The per-batch quantile is accumulated; ``c`` is set on the first
        call and then every ``abstention_update_interval`` calls to the
        mean accumulated quantile, averaged across devices. All devices
        call this on the same steps, so the collective calls line up.

        Parameters
        ----------
        ce_res : torch.Tensor
            The (detached) loss of each residue slot in the batch.
        """
        if ce_res.numel() > 0:
            q = torch.quantile(ce_res.float(), self.abstention_quantile)
        else:
            q = self.abstention_c.clone()
        self._c_quantile_sum = self._c_quantile_sum + q
        self._c_quantile_n += 1
        if (
            bool(self.abstention_c_initialized)
            and self._c_quantile_n < self.abstention_update_interval
        ):
            return
        new_c = self._c_quantile_sum / self._c_quantile_n
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            new_c = new_c.clone()
            torch.distributed.all_reduce(new_c)
            new_c /= torch.distributed.get_world_size()
        self.abstention_c.fill_(new_c.item())
        self.abstention_c_initialized.fill_(True)
        self._c_quantile_sum, self._c_quantile_n = 0.0, 0

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        *args,
        mode: str = "train",
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information,
            (iii) peptide sequences as torch Tensors.
        mode : str
            Logging key to describe the current stage.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        spectra, precursors, sequences = batch[:3]
        logits = self._forward_step(spectra, precursors)
        truth = self._tokenize_truth(sequences)
        loss, stats = self._compute_loss(
            logits,
            truth,
            self.train_label_smoothing if mode == "train" else 0.0,
            update_c=mode == "train",
        )

        log_args = dict(on_step=False, on_epoch=True, sync_dist=True)
        self.log(f"{mode}_CELoss", loss.detach(), **log_args)
        for key, value in stats.items():
            self.log(f"{mode}_{key}", value, **log_args)

        if mode == "valid" and self.calculate_precision:
            self._log_slot_metrics(logits, truth)
        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        """
        A single validation step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information,
            (iii) peptide sequences.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        return self.training_step(batch, mode="valid")

    def _decode(
        self, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Greedily decode slot logits.

        Returns
        -------
        tokens : torch.Tensor of shape (n_spectra, n_slots)
            The predicted token at each slot (never padding).
        scores : torch.Tensor of shape (n_spectra, n_slots)
            The confidence of each predicted token. For residues in the
            abstention model, this is the probability renormalized over
            the non-gap tokens; for gaps it is the gap probability.
        """
        logits = logits.clone()
        logits[..., 0] = -torch.inf  # Never predict padding.
        probs = torch.softmax(logits, dim=-1)
        tokens = probs.argmax(dim=-1)
        scores = torch.gather(probs, 2, tokens.unsqueeze(-1)).squeeze(-1)
        if self.gap_idx is not None:
            p_gap = probs[..., self.gap_idx]
            is_gap = tokens == self.gap_idx
            renorm = scores / (1 - p_gap).clamp(min=1e-10)
            scores = torch.where(is_gap, p_gap, renorm)
        return tokens, scores

    def _log_slot_metrics(
        self, logits: torch.Tensor, truth: torch.Tensor
    ) -> None:
        """
        Log slot-level validation metrics.

        A predicted residue is correct if it equals the label residue in
        the same slot (slots are aligned from the C-terminus when the
        decoder is reversed). Gaps count as unpredicted residues.
        """
        tokens, _ = self._decode(logits)
        is_stop = tokens == self.stop_token
        # Slots before the first predicted stop token.
        before_stop = torch.cumsum(is_stop.int(), dim=1) == 0
        is_gap = (
            tokens == self.gap_idx
            if self.gap_idx is not None
            else torch.zeros_like(is_stop)
        )
        pred_res = before_stop & ~is_gap
        true_res = (truth != 0) & (truth != self.stop_token)
        aa_correct = (pred_res & (tokens == truth)).sum()
        aa_precision = aa_correct / pred_res.sum().clamp(min=1)
        aa_recall = aa_correct / true_res.sum().clamp(min=1)
        # A peptide is correct if all slots up to the stop match and
        # there are no gaps.
        upto_stop = truth != 0
        pep_match = (
            ((tokens == truth) | ~upto_stop).all(dim=1)
            & ~(is_gap & before_stop).any(dim=1)
        ).float()
        log_args = dict(on_step=False, on_epoch=True, sync_dist=True)
        self.log("Peptide precision at coverage=1", pep_match.mean(), **log_args)
        self.log("AA precision at coverage=1", aa_precision, **log_args)
        self.log("AA recall at coverage=1", aa_recall, **log_args)

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information,
            (iii) spectrum identifiers as torch Tensors.

        Returns
        -------
        predictions: List[Tuple]
            For each spectrum: (spectrum identifier, charge, precursor
            m/z, peptide, peptide score, amino acid scores, calculated
            m/z). Peptides may contain gap tokens ("X"); their
            calculated m/z is NaN and the precursor filter is skipped.
        """
        spectra, precursor_info, spectrum_ids = batch[:3]
        logits = self._forward_step(spectra, precursor_info)
        if self.save_logits:
            self._save_logits(logits, precursor_info, spectrum_ids)
        tokens, scores = self._decode(logits)
        tokens = tokens.cpu().numpy()
        scores = scores.detach().cpu().numpy()

        predictions = []
        for (
            precursor_charge,
            precursor_mz,
            spectrum_i,
            pred_tokens,
            pred_scores,
        ) in zip(
            precursor_info[:, 1].cpu().detach().numpy(),
            precursor_info[:, 2].cpu().detach().numpy(),
            spectrum_ids,
            tokens,
            scores,
        ):
            stops = np.flatnonzero(pred_tokens == self.stop_token)
            n_res = stops[0] if len(stops) > 0 else len(pred_tokens)
            residues = [self.decoder._idx2aa[t] for t in pred_tokens[:n_res]]
            aa_scores = pred_scores[:n_res]
            if self.decoder.reverse:
                residues, aa_scores = residues[::-1], aa_scores[::-1]
            if len(residues) == 0:
                peptide_score, calc_mz = np.nan, np.nan
            elif GAP_TOKEN in residues:
                # The gap masses are unknown, so the precursor filter
                # cannot be applied.
                non_gap = np.array([r != GAP_TOKEN for r in residues])
                peptide_score = (
                    _aa_pep_score(aa_scores[non_gap], True)[1]
                    if non_gap.any()
                    else 0.0
                )
                calc_mz = np.nan
            else:
                calc_mz = self.peptide_mass_calculator.mass(
                    residues, precursor_charge
                )
                fits_precursor_mz = any(
                    abs(
                        _calc_mass_error(
                            calc_mz, precursor_mz, precursor_charge, isotope
                        )
                    )
                    < self.precursor_mass_tol
                    for isotope in range(
                        self.isotope_error_range[0],
                        self.isotope_error_range[1] + 1,
                    )
                )
                peptide_score = _aa_pep_score(aa_scores, fits_precursor_mz)[1]

            predictions.append(
                (
                    spectrum_i,
                    precursor_charge,
                    precursor_mz,
                    "".join(residues),
                    peptide_score,
                    aa_scores.tolist(),
                    calc_mz,
                )
            )

        return predictions

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        train_loss = self.trainer.callback_metrics["train_CELoss"].detach()
        metrics = {
            "step": self.trainer.global_step,
            "train": train_loss.item(),
        }
        self._history.append(metrics)
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics
        metrics = {
            "step": self.trainer.global_step,
            "valid": callback_metrics["valid_CELoss"].detach().item(),
        }

        if self.calculate_precision:
            metrics["valid_aa_precision"] = (
                callback_metrics["AA precision at coverage=1"].detach().item()
            )
            metrics["valid_pep_precision"] = (
                callback_metrics["Peptide precision at coverage=1"]
                .detach()
                .item()
            )
            metrics["valid_aa_recall"] = (
                callback_metrics["AA recall at coverage=1"].detach().item()
            )
        if self.tag_loss == "abstention":
            metrics["valid_gap_rate"] = (
                callback_metrics["valid_gap_rate"].detach().item()
            )
        self._history.append(metrics)
        self._log_history()

    def _save_logits(
        self,
        logits: torch.Tensor,
        precursor_info: torch.Tensor,
        spectrum_ids: Iterable,
    ) -> None:
        """
        Append a batch of per-slot log-probabilities to the logits file.

        The HDF5 file contains ``log_probs`` (n_spectra, n_slots, n_logits)
        as float16, in decoding order; the precursor m/z and charge; the
        spectrum file and index of each spectrum; the vocabulary (token
        index, residue, mass); and the attributes needed for decoding.
        """
        import h5py

        log_probs = (
            torch.log_softmax(logits.float(), dim=-1)
            .clamp(min=-60)
            .half()
            .cpu()
            .numpy()
        )
        n, n_slots, n_logits = log_probs.shape
        if self._logits_file is None:
            if self.out_writer is None:
                raise ValueError("save_logits requires an output writer")
            path = Path(self.out_writer.filename)
            rank = self.global_rank if self._trainer is not None else 0
            world = self.trainer.world_size if self._trainer is not None else 1
            suffix = f".rank{rank}" if world > 1 else ""
            path = path.with_name(f"{path.stem}{suffix}.logits.h5")
            f = h5py.File(path, "w")
            f.create_dataset(
                "log_probs",
                shape=(0, n_slots, n_logits),
                maxshape=(None, n_slots, n_logits),
                chunks=(64, n_slots, n_logits),
                dtype="float16",
                compression="lzf",
            )
            for name, dtype in [
                ("precursor_mz", "float64"),
                ("precursor_charge", "int32"),
                ("spectrum_file", h5py.string_dtype()),
                ("spectrum_index", h5py.string_dtype()),
            ]:
                f.create_dataset(name, (0,), maxshape=(None,), dtype=dtype)
            vocab = sorted(self.decoder._idx2aa.items())
            masses = self.decoder._peptide_mass.masses
            f["vocab_index"] = np.array([i for i, _ in vocab])
            f.create_dataset(
                "vocab_aa",
                data=[aa for _, aa in vocab],
                dtype=h5py.string_dtype(),
            )
            f["vocab_mass"] = np.array(
                [masses.get(aa, np.nan) for _, aa in vocab]
            )
            f.attrs["stop_token"] = self.stop_token
            f.attrs["reverse"] = bool(self.decoder.reverse)
            f.attrs["precursor_mass_tol"] = float(self.precursor_mass_tol)
            f.attrs["isotope_error_range"] = np.array(self.isotope_error_range)
            f.attrs["tag_loss"] = self.tag_loss
            self._logits_file = f
        f = self._logits_file
        start = f["log_probs"].shape[0]
        for name in f:
            if not name.startswith("vocab"):
                f[name].resize(start + n, axis=0)
        f["log_probs"][start:] = log_probs
        f["precursor_mz"][start:] = precursor_info[:, 2].cpu().numpy()
        f["precursor_charge"][start:] = precursor_info[:, 1].cpu().numpy()
        ids = [tuple(sid) for sid in spectrum_ids]
        f["spectrum_file"][start:] = [str(i[0]) for i in ids]
        f["spectrum_index"][start:] = [str(i[1]) for i in ids]

    def on_predict_end(self) -> None:
        """Close the logits file, if any."""
        if self._logits_file is not None:
            self._logits_file.close()
            self._logits_file = None

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        if self.out_writer is None:
            return
        # Triply nested lists: results -> batch -> step -> spectrum.
        for (
            spectrum_i,
            charge,
            precursor_mz,
            peptide,
            peptide_score,
            aa_scores,
            calc_mz,
        ) in outputs:
            if len(peptide) == 0:
                continue
            self.out_writer.psms.append(
                ms_io.PepSpecMatch(
                    sequence=peptide,
                    spectrum_id=tuple(spectrum_i),
                    peptide_score=peptide_score,
                    charge=int(charge),
                    calc_mz="null" if np.isnan(calc_mz) else calc_mz,
                    exp_mz=precursor_mz,
                    aa_scores=aa_scores,
                )
            )

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) == 0:
            return
        if len(self._history) == 1:
            header = "Step\tTrain loss\tValid loss\t"
            if self.calculate_precision:
                header += "Peptide precision\tAA precision\tAA recall\t"
            if self.tag_loss == "abstention":
                header += "Gap rate"

            logger.info(header)
        metrics = self._history[-1]
        if metrics["step"] % self.n_log == 0:
            msg = "%i\t%.6f\t%.6f"
            vals = [
                metrics["step"],
                metrics.get("train", np.nan),
                metrics.get("valid", np.nan),
            ]

            if self.calculate_precision:
                msg += "\t%.6f\t%.6f\t%.6f"
                vals += [
                    metrics.get("valid_pep_precision", np.nan),
                    metrics.get("valid_aa_precision", np.nan),
                    metrics.get("valid_aa_recall", np.nan),
                ]
            if self.tag_loss == "abstention":
                msg += "\t%.6f"
                vals.append(metrics.get("valid_gap_rate", np.nan))

            logger.info(msg, *vals)
            if self.tb_summarywriter is not None:
                for descr, key in [
                    ("loss/train_crossentropy_loss", "train"),
                    ("loss/val_crossentropy_loss", "valid"),
                    ("eval/val_pep_precision", "valid_pep_precision"),
                    ("eval/val_aa_precision", "valid_aa_precision"),
                    ("eval/val_aa_recall", "valid_aa_recall"),
                    ("eval/val_gap_rate", "valid_gap_rate"),
                ]:
                    metric_value = metrics.get(key, np.nan)
                    if not np.isnan(metric_value):
                        self.tb_summarywriter.add_scalar(
                            descr, metric_value, metrics["step"]
                        )

    def configure_optimizers(
        self,
    ) -> Tuple[List[torch.optim.Optimizer], Dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for
        training.

        Returns
        -------
        Tuple[List[torch.optim.Optimizer], Dict[str, Any]]
            The initialized Adam optimizer and its learning rate
            scheduler.
        """
        optimizer = torch.optim.Adam(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer, self.warmup_iters, self.cosine_schedule_period_iters
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


class DbSpec2Pep(Spec2Pep):
    """
    Subclass of Spec2Pep for the use of Casanovo as an MS/MS database
    search score function.

    Uses teacher forcing to 'query' Casanovo to score a peptide-spectrum
    pair. Higher scores indicate a better match between the peptide and
    spectrum. The amino acid-level scores are also returned.

    Also note that although teacher-forcing is used within this method,
    there is *no training* involved. This is a prediction-only method.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.psm_batch_size = None

    def predict_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray],
        *args,
    ) -> List[ms_io.PepSpecMatch]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]
            A batch of (i) MS/MS spectra, (ii) precursor information,
            (iii) spectrum identifiers, (iv) candidate peptides.

        Returns
        -------
        predictions: List[ms_io.PepSpecMatch]
            Predicted PSMs for the given batch of spectra.
        """
        predictions_all = collections.defaultdict(list)
        for start_i in range(0, len(batch[0]), self.psm_batch_size):
            psm_batch = [
                b[start_i : start_i + self.psm_batch_size] for b in batch
            ]
            pred, truth = self.forward(
                psm_batch[0], psm_batch[1], psm_batch[3]
            )
            pred = self.softmax(pred)
            batch_peptide_scores, batch_aa_scores = _calc_match_score(
                pred, truth, self.decoder.reverse
            )
            for (
                charge,
                precursor_mz,
                spectrum_i,
                peptide_score,
                aa_scores,
                peptide,
            ) in zip(
                psm_batch[1][:, 1].cpu().detach().numpy(),
                psm_batch[1][:, 2].cpu().detach().numpy(),
                psm_batch[2],
                batch_peptide_scores,
                batch_aa_scores,
                psm_batch[3],
            ):
                spectrum_i = tuple(spectrum_i)
                predictions_all[spectrum_i].append(
                    ms_io.PepSpecMatch(
                        sequence=peptide,
                        spectrum_id=spectrum_i,
                        peptide_score=peptide_score,
                        charge=int(charge),
                        calc_mz=self.peptide_mass_calculator.mass(
                            peptide, charge
                        ),
                        exp_mz=precursor_mz,
                        aa_scores=aa_scores,
                        protein=self.protein_database.get_associated_protein(
                            peptide
                        ),
                    )
                )
        # Filter the top-scoring prediction(s) for each spectrum.
        predictions = list(
            itertools.chain.from_iterable(
                [
                    *(
                        sorted(
                            spectrum_predictions,
                            key=lambda p: p.peptide_score,
                            reverse=True,
                        )[: self.top_match]
                        for spectrum_predictions in predictions_all.values()
                    )
                ]
            )
        )
        return predictions


def _calc_match_score(
    batch_all_aa_scores: torch.Tensor,
    truth_aa_indices: torch.Tensor,
    decoder_reverse: bool = False,
) -> Tuple[List[float], List[np.ndarray]]:
    """
    Calculate the score between the input spectra and associated
    peptide.

    Take in teacher-forced scoring of amino acids of the peptides (in a
    batch) and use the truth labels to calculate a score between the
    input spectra and associated peptide.

    Parameters
    ----------
    batch_all_aa_scores : torch.Tensor
        Amino acid scores for all amino acids in the vocabulary for
        every prediction made to generate the associated peptide (for an
        entire batch).
    truth_aa_indices : torch.Tensor
        Indices of the score for each actual amino acid in the peptide
        (for an entire batch).
    decoder_reverse : bool
        Whether the decoder is reversed.

    Returns
    -------
    peptide_scores: List[float]
        The peptide score for each PSM in the batch.
    aa_scores : List[np.ndarray]
        The amino acid scores for each PSM in the batch.
    """
    # Remove trailing tokens from predictions based on decoder reversal.
    if not decoder_reverse:
        batch_all_aa_scores = batch_all_aa_scores[:, 1:]
    else:
        batch_all_aa_scores = batch_all_aa_scores[:, :-1]

    # Vectorized scoring using efficient indexing.
    rows = (
        torch.arange(batch_all_aa_scores.shape[0])
        .unsqueeze(-1)
        .expand(-1, batch_all_aa_scores.shape[1])
    )
    cols = torch.arange(0, batch_all_aa_scores.shape[1]).expand_as(rows)

    per_aa_scores = batch_all_aa_scores[rows, cols, truth_aa_indices]
    per_aa_scores = per_aa_scores.cpu().detach().numpy()
    per_aa_scores[per_aa_scores == 0] += 1e-10
    score_mask = (truth_aa_indices != 0).cpu().detach().numpy()
    peptide_scores, aa_scores = [], []
    for psm_score, psm_mask in zip(per_aa_scores, score_mask):
        psm_aa_scores, psm_peptide_score = _aa_pep_score(
            psm_score[psm_mask], True
        )
        peptide_scores.append(psm_peptide_score)
        aa_scores.append(psm_aa_scores)

    return peptide_scores, aa_scores


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by cosine
    shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning
        rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the
        learning rate.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        cosine_schedule_period_iters: int,
    ):
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (
            1 + np.cos(np.pi * epoch / self.cosine_schedule_period_iters)
        )
        if epoch <= self.warmup_iters:
            lr_factor *= epoch / self.warmup_iters
        # Return a Python float: NumPy scalars in the scheduler state can't
        # be loaded from checkpoints with torch.load(weights_only=True).
        return float(lr_factor)


def _calc_mass_error(
    calc_mz: float, obs_mz: float, charge: int, isotope: int = 0
) -> float:
    """
    Calculate the mass error in ppm between the theoretical m/z and the
    observed m/z, optionally accounting for an isotopologue mismatch.

    Parameters
    ----------
    calc_mz : float
        The theoretical m/z.
    obs_mz : float
        The observed m/z.
    charge : int
        The charge.
    isotope : int
        Correct for the given number of C13 isotopes (default: 0).

    Returns
    -------
    float
        The mass error in ppm.
    """
    return (calc_mz - (obs_mz - isotope * 1.00335 / charge)) / obs_mz * 10**6


def _aa_pep_score(
    aa_scores: np.ndarray, fits_precursor_mz: bool
) -> Tuple[np.ndarray, float]:
    """
    Calculate amino acid and peptide-level confidence score from the raw
    amino acid scores.

    The peptide score is the mean of the raw amino acid scores. The
    amino acid scores are the mean of the raw amino acid scores and the
    peptide score.

    Parameters
    ----------
    aa_scores : np.ndarray
        Amino acid level confidence scores.
    fits_precursor_mz : bool
        Flag indicating whether the prediction fits the precursor m/z
        filter.

    Returns
    -------
    aa_scores : np.ndarray
        The amino acid scores.
    peptide_score : float
        The peptide score.
    """
    peptide_score = np.exp(np.mean(np.log(aa_scores)))
    aa_scores = (aa_scores + peptide_score) / 2
    if not fits_precursor_mz:
        peptide_score -= 1
    return aa_scores, peptide_score
