#!/usr/bin/env python3
"""Final Phase-2C-informed temporal refinement architectures.

Scientific family is CLOSED to:
  G, P256_REL, P128_REL, R_STATIC, R_ATTN.
No loader, optimizer, selector, or graph-access code lives here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence, pad_sequence

SCRIPT_VERSION = "1.0.0"
ARMS = ("G", "P256_REL", "P128_REL", "R_STATIC", "R_ATTN")
PURE_ARMS = ("G", "P256_REL", "P128_REL")
RESIDUAL_ARMS = ("R_STATIC", "R_ATTN")
PROMOTION_CANDIDATES = ("P256_REL", "P128_REL", "R_ATTN")

D_MODEL = 128
NUM_HEADS = 4
ATTN_BOTTLENECK = 64
HEAD_DIM = ATTN_BOTTLENECK // NUM_HEADS
DROPOUT = 0.05
MAX_SEQUENCE_LENGTH = 12
HISTORY_WIDTH = 137
READOUT_PARAMS = 75_394
GRU_ENCODER_PARAMS = 136_064
P256_ENCODER_PARAMS = 169_484
P128_ENCODER_PARAMS = 136_588
R_STATIC_BRANCH_PARAMS = 33_293
R_ATTN_BRANCH_PARAMS = 33_357

EXPECTED_PARAMETER_COUNTS = {
    "G": {
        "encoder_or_backbone": GRU_ENCODER_PARAMS,
        "branch": 0,
        "readout": READOUT_PARAMS,
        "total_owned": GRU_ENCODER_PARAMS + READOUT_PARAMS,
        "trainable_stage": GRU_ENCODER_PARAMS + READOUT_PARAMS,
    },
    "P256_REL": {
        "encoder_or_backbone": P256_ENCODER_PARAMS,
        "branch": 0,
        "readout": READOUT_PARAMS,
        "total_owned": P256_ENCODER_PARAMS + READOUT_PARAMS,
        "trainable_stage": P256_ENCODER_PARAMS + READOUT_PARAMS,
    },
    "P128_REL": {
        "encoder_or_backbone": P128_ENCODER_PARAMS,
        "branch": 0,
        "readout": READOUT_PARAMS,
        "total_owned": P128_ENCODER_PARAMS + READOUT_PARAMS,
        "trainable_stage": P128_ENCODER_PARAMS + READOUT_PARAMS,
    },
    "R_STATIC": {
        "encoder_or_backbone": GRU_ENCODER_PARAMS,
        "branch": R_STATIC_BRANCH_PARAMS,
        "readout": READOUT_PARAMS,
        "total_owned": GRU_ENCODER_PARAMS + READOUT_PARAMS + R_STATIC_BRANCH_PARAMS,
        "trainable_stage": R_STATIC_BRANCH_PARAMS,
    },
    "R_ATTN": {
        "encoder_or_backbone": GRU_ENCODER_PARAMS,
        "branch": R_ATTN_BRANCH_PARAMS,
        "readout": READOUT_PARAMS,
        "total_owned": GRU_ENCODER_PARAMS + READOUT_PARAMS + R_ATTN_BRANCH_PARAMS,
        "trainable_stage": R_ATTN_BRANCH_PARAMS,
    },
}

Intervention = Literal[
    "none",
    "gate_off",
    "content_neutralized",
    "relative_bias_neutralized",
    "uniform",
]


@dataclass(slots=True)
class OrderedEncoding:
    last_valid_state: torch.Tensor
    valid_lengths: torch.Tensor


@dataclass(slots=True)
class GRUSequenceTapOutput:
    incumbent_state: torch.Tensor
    raw_compacted_sequence: torch.Tensor
    raw_last_state: torch.Tensor
    valid_lengths: torch.Tensor
    nonempty_mask: torch.Tensor


class ShallowRelativeTransformer(nn.Module):
    """One-layer causal T0 with one head-shared compacted relative-lag bias.

    This preserves Phase-2C T0's exact frontend, d_model=128, 4 heads,
    pre-norm GELU Transformer layer, input dropout .05 and last-valid-token
    readout. The only architectural additions are the declared FF width and a
    12-scalar zero-initialized relative-lag table (distance 0..11).
    """

    def __init__(
        self,
        *,
        input_dim: int = HISTORY_WIDTH,
        hidden_dim: int = D_MODEL,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
        num_heads: int = NUM_HEADS,
        feedforward_dim: int = 256,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if hidden_dim != 128 or num_heads != 4 or max_sequence_length != 12:
            raise ValueError("Final refinement is frozen to d_model=128, heads=4, T=12")
        if feedforward_dim not in (128, 256):
            raise ValueError("Only frozen FF widths 128 and 256 are permitted")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_sequence_length = int(max_sequence_length)
        self.num_heads = int(num_heads)
        self.feedforward_dim = int(feedforward_dim)
        self.dropout_p = float(dropout)

        # Construct in the same order as the incumbent OrderedTemporalEncoder.
        self.value_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.observed_projection = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.lag_embedding = nn.Embedding(self.max_sequence_length, self.hidden_dim)
        self.input_dropout = nn.Dropout(self.dropout_p)
        self.layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Zero construction consumes no RNG and therefore does not disturb the
        # matched T0 initialization trajectory.
        self.relative_lag_bias = nn.Parameter(torch.zeros(self.max_sequence_length))
        self.output_norm = nn.LayerNorm(self.hidden_dim)

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "encoder_type": "shallow_relative_transformer",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": 1,
            "dropout": self.dropout_p,
            "dropout_policy": "shared_projected_input_dropout",
            "max_sequence_length": self.max_sequence_length,
            "transformer_num_heads": self.num_heads,
            "transformer_feedforward_dim": self.feedforward_dim,
            "transformer_causal_mask": True,
            "activation": "gelu",
            "norm_first": True,
            "internal_transformer_dropout": 0.0,
            "positional_encoding": "learned_recency_lag_embedding",
            "relative_lag_bias": "head_shared_distance_0_to_11_exact_zero_init",
            "relative_lag_convention": "q-k in compacted valid chronology; 0=self",
            "final_state_policy": "last_valid_hidden_state",
        }

    def _relative_bias_matrix(self, length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        q = torch.arange(length, device=device).unsqueeze(1)
        k = torch.arange(length, device=device).unsqueeze(0)
        distance = (q - k).clamp(min=0, max=self.max_sequence_length - 1)
        return self.relative_lag_bias.to(device=device, dtype=dtype)[distance]

    def _safe_relative_self_attention(self, x: torch.Tensor, key_padding_bool: torch.Tensor) -> torch.Tensor:
        mha = self.layer.self_attn
        if not bool(mha._qkv_same_embed_dim):
            raise RuntimeError("Frozen relative Transformer requires shared Q/K/V embed_dim")
        if mha.bias_k is not None or mha.bias_v is not None or bool(mha.add_zero_attn):
            raise RuntimeError("Frozen relative Transformer forbids bias_k/bias_v/add_zero_attn")
        if float(mha.dropout) != 0.0:
            raise RuntimeError("Frozen relative Transformer requires zero internal attention dropout")
        batch, length, embed_dim = x.shape
        head_dim = embed_dim // self.num_heads
        qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, length, self.num_heads, head_dim).transpose(1, 2)
        k = k.reshape(batch, length, self.num_heads, head_dim).transpose(1, 2)
        v = v.reshape(batch, length, self.num_heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(head_dim))
        scores = scores + self._relative_bias_matrix(length, device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        positions = torch.arange(length, device=x.device)
        causal_allowed = positions.unsqueeze(0) <= positions.unsqueeze(1)
        key_allowed = ~key_padding_bool
        allowed = causal_allowed.unsqueeze(0).unsqueeze(0) & key_allowed.unsqueeze(1).unsqueeze(1)
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        if not bool(torch.isfinite(weights).all().item()):
            raise FloatingPointError("relative Transformer attention produced nonfinite weights")
        attended = torch.matmul(weights, v)
        attended = attended.transpose(1, 2).contiguous().reshape(batch, length, embed_dim)
        return F.linear(attended, mha.out_proj.weight, mha.out_proj.bias)

    def _layer_forward(self, x: torch.Tensor, key_padding_bool: torch.Tensor) -> torch.Tensor:
        # Exact TransformerEncoderLayer(norm_first=True, dropout=0) algebra.
        sa_input = self.layer.norm1(x)
        sa = self._safe_relative_self_attention(sa_input, key_padding_bool)
        x = x + self.layer.dropout1(sa)
        ff_input = self.layer.norm2(x)
        ff = self.layer.linear2(self.layer.dropout(self.layer.activation(self.layer.linear1(ff_input))))
        return x + self.layer.dropout2(ff)

    def forward(
        self,
        history: torch.Tensor,
        timestep_mask: torch.Tensor,
        feature_observed_mask: torch.Tensor | None = None,
    ) -> OrderedEncoding:
        if history.ndim != 3 or timestep_mask.shape != history.shape[:2] or timestep_mask.dtype != torch.bool:
            raise ValueError("history/timestep mask contract changed")
        if int(history.shape[-1]) != self.input_dim or int(history.shape[1]) > self.max_sequence_length:
            raise ValueError("history dimensions exceed frozen contract")
        if feature_observed_mask is None:
            observed = timestep_mask.unsqueeze(-1).expand_as(history).to(dtype=history.dtype)
        else:
            if feature_observed_mask.shape != history.shape or feature_observed_mask.dtype != torch.bool:
                raise ValueError("feature_observed_mask contract changed")
            observed = feature_observed_mask.to(dtype=history.dtype)

        lengths = timestep_mask.sum(dim=1, dtype=torch.long)
        output = history.new_zeros((int(history.shape[0]), self.hidden_dim))
        nonempty = torch.nonzero(lengths > 0, as_tuple=False).flatten()
        if nonempty.numel() == 0:
            return OrderedEncoding(output, lengths)
        nonempty_lengths = lengths[nonempty]
        sequences: list[torch.Tensor] = []
        for row_index in nonempty.detach().cpu().tolist():
            valid = timestep_mask[row_index]
            values = history[row_index, valid]
            obs = observed[row_index, valid]
            length = int(values.shape[0])
            chronological = torch.arange(length, device=history.device)
            lag_index = (length - 1 - chronological).clamp(max=self.max_sequence_length - 1)
            encoded = self.value_projection(values) + self.observed_projection(obs) + self.lag_embedding(lag_index)
            sequences.append(self.input_dropout(encoded))
        padded = pad_sequence(sequences, batch_first=True)
        positions = torch.arange(int(padded.shape[1]), device=history.device)
        key_padding_bool = positions.unsqueeze(0) >= nonempty_lengths.unsqueeze(1)
        x = self._layer_forward(padded, key_padding_bool)
        rows = torch.arange(int(nonempty.numel()), device=history.device)
        last = self.output_norm(x[rows, nonempty_lengths - 1])
        output = output.index_copy(0, nonempty, last)
        return OrderedEncoding(output, lengths)


class GRUSequenceTap(nn.Module):
    """Zero-parameter hook that exposes the exact live GRU sequence.

    The tap calls the incumbent OrderedTemporalEncoder exactly once and captures
    its own recurrent PackedSequence output/state via a temporary forward hook.
    No frontend, compaction, lag indexing, dropout, or recurrent operation is
    reimplemented.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        encoder: nn.Module,
        history: torch.Tensor,
        timestep_mask: torch.Tensor,
        feature_observed_mask: torch.Tensor | None = None,
    ) -> GRUSequenceTapOutput:
        config = getattr(encoder, "config", None)
        recurrent = getattr(encoder, "recurrent", None)
        if config is None or getattr(config, "encoder_type", None) != "gru" or recurrent is None:
            raise TypeError("GRUSequenceTap requires the exact incumbent GRU OrderedTemporalEncoder")
        captured: dict[str, Any] = {}

        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            captured["output"] = output

        handle = recurrent.register_forward_hook(hook)
        try:
            incumbent = encoder(history, timestep_mask, feature_observed_mask)
        finally:
            handle.remove()

        lengths = incumbent.valid_lengths
        n, t = int(history.shape[0]), int(history.shape[1])
        raw_sequence = history.new_zeros((n, t, int(encoder.output_dim)))
        raw_last = history.new_zeros((n, int(encoder.output_dim)))
        nonempty = torch.nonzero(lengths > 0, as_tuple=False).flatten()
        if nonempty.numel() == 0:
            return GRUSequenceTapOutput(
                incumbent_state=incumbent.last_valid_state,
                raw_compacted_sequence=raw_sequence,
                raw_last_state=raw_last,
                valid_lengths=lengths,
                nonempty_mask=lengths > 0,
            )
        if "output" not in captured:
            raise RuntimeError("GRU recurrent hook did not fire")
        packed_output, recurrent_state = captured["output"]
        if not isinstance(packed_output, PackedSequence):
            raise RuntimeError("incumbent GRU no longer returned a PackedSequence")
        hidden = recurrent_state[0] if isinstance(recurrent_state, tuple) else recurrent_state
        compacted, unpacked_lengths = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=t,
        )
        expected_lengths = lengths[nonempty].detach().cpu()
        if not torch.equal(unpacked_lengths.detach().cpu(), expected_lengths):
            raise RuntimeError("GRU tap unpacked lengths differ from incumbent compaction")
        raw_sequence = raw_sequence.index_copy(0, nonempty, compacted)
        raw_last = raw_last.index_copy(0, nonempty, hidden[-1])

        # This identity is structural: the incumbent forward uses exactly
        # output_norm(hidden[-1]) for nonempty rows.
        reproduced = history.new_zeros(incumbent.last_valid_state.shape)
        reproduced_nonempty = encoder.output_norm(hidden[-1])
        reproduced = reproduced.index_copy(0, nonempty, reproduced_nonempty)
        if not torch.equal(reproduced, incumbent.last_valid_state):
            max_abs = float((reproduced - incumbent.last_valid_state).detach().abs().max().item())
            raise RuntimeError(f"GRU tap failed exact incumbent-state recovery; max_abs={max_abs}")
        return GRUSequenceTapOutput(
            incumbent_state=incumbent.last_valid_state,
            raw_compacted_sequence=raw_sequence,
            raw_last_state=raw_last,
            valid_lengths=lengths,
            nonempty_mask=lengths > 0,
        )


class StaticRecencyResidual(nn.Module):
    """Capacity-matched non-attention control over the full GRU sequence."""

    def __init__(self) -> None:
        super().__init__()
        self.context_norm = nn.LayerNorm(D_MODEL)
        self.lag_logits = nn.Parameter(torch.zeros(MAX_SEQUENCE_LENGTH))
        self.ff1 = nn.Linear(D_MODEL, D_MODEL)
        self.ff2 = nn.Linear(D_MODEL, D_MODEL)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor, *, intervention: Intervention = "none") -> torch.Tensor:
        if intervention not in ("none", "gate_off"):
            raise ValueError("R_STATIC supports only none/gate_off")
        z = self.context_norm(sequence)
        n, t, _ = z.shape
        positions = torch.arange(t, device=z.device).unsqueeze(0)
        valid = positions < lengths.unsqueeze(1)
        distance = (lengths.unsqueeze(1) - 1 - positions).clamp(min=0, max=MAX_SEQUENCE_LENGTH - 1)
        scores = self.lag_logits.to(z.dtype)[distance].masked_fill(~valid, float("-inf"))
        empty = lengths == 0
        safe_scores = scores.clone()
        if bool(empty.any().item()):
            safe_scores[empty] = 0.0
        weights = torch.softmax(safe_scores, dim=1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        pooled = torch.sum(weights.unsqueeze(-1) * z, dim=1)
        residual = self.ff2(F.gelu(self.ff1(pooled)))
        gate = torch.zeros_like(self.gamma) if intervention == "gate_off" else torch.tanh(self.gamma)
        correction = gate * residual
        return torch.where(empty.unsqueeze(1), torch.zeros_like(correction), correction)


class AttentionResidual(nn.Module):
    """Four-head content-dependent residual over contextualized GRU states."""

    def __init__(self) -> None:
        super().__init__()
        self.context_norm = nn.LayerNorm(D_MODEL)
        self.q_proj = nn.Linear(D_MODEL, ATTN_BOTTLENECK)
        self.k_proj = nn.Linear(D_MODEL, ATTN_BOTTLENECK)
        self.v_proj = nn.Linear(D_MODEL, ATTN_BOTTLENECK)
        self.out_proj = nn.Linear(ATTN_BOTTLENECK, D_MODEL)
        self.relative_lag_bias = nn.Parameter(torch.zeros(MAX_SEQUENCE_LENGTH))
        self.gamma = nn.Parameter(torch.zeros(()))

    def _scores(
        self,
        z: torch.Tensor,
        lengths: torch.Tensor,
        *,
        intervention: Intervention,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, t, _ = z.shape
        positions = torch.arange(t, device=z.device).unsqueeze(0)
        valid = positions < lengths.unsqueeze(1)
        last_index = (lengths - 1).clamp_min(0)
        rows = torch.arange(n, device=z.device)
        q_source = z[rows, last_index]
        q = self.q_proj(q_source).reshape(n, NUM_HEADS, HEAD_DIM)
        k = self.k_proj(z).reshape(n, t, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        if intervention in ("content_neutralized", "uniform"):
            content = z.new_zeros((n, NUM_HEADS, t))
        else:
            content = torch.sum(q.unsqueeze(2) * k, dim=-1) / math.sqrt(float(HEAD_DIM))
        distance = (lengths.unsqueeze(1) - 1 - positions).clamp(min=0, max=MAX_SEQUENCE_LENGTH - 1)
        if intervention in ("relative_bias_neutralized", "uniform"):
            rel = z.new_zeros((n, t))
        else:
            rel = self.relative_lag_bias.to(z.dtype)[distance]
        scores = content + rel.unsqueeze(1)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        empty = lengths == 0
        if bool(empty.any().item()):
            scores = scores.clone()
            scores[empty] = 0.0
        return scores, valid

    def forward(
        self,
        sequence: torch.Tensor,
        lengths: torch.Tensor,
        *,
        intervention: Intervention = "none",
    ) -> torch.Tensor:
        if intervention not in ("none", "gate_off", "content_neutralized", "relative_bias_neutralized", "uniform"):
            raise ValueError(f"unknown R_ATTN intervention: {intervention}")
        z = self.context_norm(sequence)
        scores, valid = self._scores(z, lengths, intervention=intervention)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(valid.unsqueeze(1), weights, torch.zeros_like(weights))
        v = self.v_proj(z).reshape(z.shape[0], z.shape[1], NUM_HEADS, HEAD_DIM).transpose(1, 2)
        per_head = torch.matmul(weights.unsqueeze(2), v).squeeze(2)
        residual = self.out_proj(per_head.reshape(z.shape[0], ATTN_BOTTLENECK))
        gate = torch.zeros_like(self.gamma) if intervention == "gate_off" else torch.tanh(self.gamma)
        correction = gate * residual
        empty = lengths == 0
        return torch.where(empty.unsqueeze(1), torch.zeros_like(correction), correction)


class CachedOrderedSuffix(nn.Module):
    def __init__(self, encoder: nn.Module, readout: nn.Module) -> None:
        super().__init__()
        self.ordered_encoder = encoder
        self.factorized_readout = readout

    def forward(self, sample: dict[str, Any]) -> tuple[Any, Any]:
        encoded = self.ordered_encoder(
            sample["history_values"], sample["history_timestep_mask"], sample["history_observed_mask"]
        )
        result = _readout(self.factorized_readout, sample, encoded.last_valid_state)
        return encoded, result


class FrozenGRUResidualSuffix(nn.Module):
    """Frozen mature G + trainable residual branch + frozen complete readout."""

    def __init__(self, gru_encoder: nn.Module, readout: nn.Module, branch: nn.Module) -> None:
        super().__init__()
        self.gru_encoder = gru_encoder
        self.factorized_readout = readout
        self.sequence_tap = GRUSequenceTap()
        self.branch = branch
        for p in self.gru_encoder.parameters():
            p.requires_grad_(False)
        for p in self.factorized_readout.parameters():
            p.requires_grad_(False)
        for p in self.branch.parameters():
            p.requires_grad_(True)
        self.gru_encoder.eval()
        self.factorized_readout.eval()

    def train(self, mode: bool = True) -> "FrozenGRUResidualSuffix":
        super().train(mode)
        self.gru_encoder.eval()
        self.factorized_readout.eval()
        self.branch.train(mode)
        return self

    def forward(self, sample: dict[str, Any], *, intervention: Intervention = "none") -> tuple[GRUSequenceTapOutput, Any]:
        tap = self.sequence_tap(
            self.gru_encoder,
            sample["history_values"], sample["history_timestep_mask"], sample["history_observed_mask"]
        )
        correction = self.branch(tap.raw_compacted_sequence, tap.valid_lengths, intervention=intervention)
        nonempty = tap.nonempty_mask
        ordered = sample["history_values"].new_zeros(tap.incumbent_state.shape)
        if bool(nonempty.any().item()):
            revised_raw = tap.raw_last_state[nonempty] + correction[nonempty]
            revised = self.gru_encoder.output_norm(revised_raw)
            ordered = ordered.index_copy(0, torch.nonzero(nonempty, as_tuple=False).flatten(), revised)
        result = _readout(self.factorized_readout, sample, ordered)
        return tap, result


def _readout(readout: nn.Module, sample: dict[str, Any], ordered_state: torch.Tensor) -> Any:
    zero_alpha = sample["base_prediction"].new_zeros(())
    return readout(
        base_prediction=sample["base_prediction"],
        graph_state=sample["graph_state"],
        ordered_state=ordered_state,
        autoregressive_state=sample["autoregressive_state"],
        hazard_query_state=sample["hazard_query_state"],
        node_batch_index=sample["node_batch_index"],
        graph_count=int(sample["graph_count"]),
        graph_delta_alpha=zero_alpha,
        aggregation_mask=sample["aggregation_mask"],
    )


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(int(p.numel()) for p in module.parameters() if (p.requires_grad or not trainable_only))


def verify_zero_readout_outputs(readout: nn.Module) -> None:
    for branch_name in ("tract_ranking_branch", "month_level_branch"):
        branch = getattr(readout, branch_name)
        last = branch[-1]
        if not isinstance(last, nn.Linear):
            raise RuntimeError(f"{branch_name} terminal module is not Linear")
        if not torch.equal(last.weight.detach(), torch.zeros_like(last.weight.detach())):
            raise RuntimeError(f"{branch_name} terminal weight is not exact zero")
        if not torch.equal(last.bias.detach(), torch.zeros_like(last.bias.detach())):
            raise RuntimeError(f"{branch_name} terminal bias is not exact zero")


def build_g_encoder(*, ordered_cls: Any, ordered_config_cls: Any, history_width: int, sequence_length: int) -> nn.Module:
    return ordered_cls(
        ordered_config_cls(
            input_dim=history_width,
            hidden_dim=D_MODEL,
            encoder_type="gru",
            num_layers=1,
            dropout=DROPOUT,
            max_sequence_length=sequence_length,
            transformer_num_heads=NUM_HEADS,
            transformer_feedforward_dim=None,
        )
    )


def build_p_encoder(arm: str, *, history_width: int, sequence_length: int) -> nn.Module:
    if arm not in ("P256_REL", "P128_REL"):
        raise ValueError("pure relative arm must be P256_REL or P128_REL")
    return ShallowRelativeTransformer(
        input_dim=history_width,
        hidden_dim=D_MODEL,
        max_sequence_length=sequence_length,
        num_heads=NUM_HEADS,
        feedforward_dim=256 if arm == "P256_REL" else 128,
        dropout=DROPOUT,
    )


def _construct_readout(factorized_cls: Any, dims: dict[str, int]) -> nn.Module:
    return factorized_cls(
        graph_state_dim=int(dims["graph_dim"]),
        ordered_dim=int(dims["ordered_dim"]),
        autoregressive_dim=int(dims["ar_dim"]),
        hazard_query_dim=int(dims["query_dim"]),
        hidden_dim=int(dims["readout_hidden_dim"]),
        factorized=True,
    )


def build_pure_suffix(
    arm: str,
    *,
    ordered_cls: Any,
    ordered_config_cls: Any,
    factorized_cls: Any,
    dims: dict[str, int],
    device: torch.device,
    dtype: torch.dtype,
    encoder_seed: int,
    readout_seed: int,
) -> CachedOrderedSuffix:
    if arm not in PURE_ARMS:
        raise ValueError("pure suffix arm must be G/P256_REL/P128_REL")
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    try:
        torch.manual_seed(int(encoder_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(encoder_seed))
        if arm == "G":
            encoder = build_g_encoder(
                ordered_cls=ordered_cls,
                ordered_config_cls=ordered_config_cls,
                history_width=int(dims["history_width"]),
                sequence_length=int(dims["sequence_length"]),
            )
        else:
            encoder = build_p_encoder(
                arm,
                history_width=int(dims["history_width"]),
                sequence_length=int(dims["sequence_length"]),
            )
        torch.manual_seed(int(readout_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(readout_seed))
        readout = _construct_readout(factorized_cls, dims)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    suffix = CachedOrderedSuffix(encoder, readout).to(device=device, dtype=dtype)
    for p in suffix.parameters():
        p.requires_grad_(True)
    verify_zero_readout_outputs(suffix.factorized_readout)
    return suffix


def build_residual_suffix_from_mature_g(
    arm: str,
    *,
    mature_g_suffix: CachedOrderedSuffix,
    branch_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> FrozenGRUResidualSuffix:
    if arm not in RESIDUAL_ARMS:
        raise ValueError("residual arm must be R_STATIC or R_ATTN")
    # The caller must provide a private clone of the exact mature G suffix.
    gru = mature_g_suffix.ordered_encoder
    readout = mature_g_suffix.factorized_readout
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    try:
        torch.manual_seed(int(branch_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(branch_seed))
        branch = StaticRecencyResidual() if arm == "R_STATIC" else AttentionResidual()
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    suffix = FrozenGRUResidualSuffix(gru, readout, branch).to(device=device, dtype=dtype)
    return suffix


__all__ = [
    "ARMS", "PURE_ARMS", "RESIDUAL_ARMS", "PROMOTION_CANDIDATES",
    "EXPECTED_PARAMETER_COUNTS", "READOUT_PARAMS", "GRU_ENCODER_PARAMS",
    "P256_ENCODER_PARAMS", "P128_ENCODER_PARAMS", "R_STATIC_BRANCH_PARAMS",
    "R_ATTN_BRANCH_PARAMS", "ShallowRelativeTransformer", "GRUSequenceTap",
    "StaticRecencyResidual", "AttentionResidual", "CachedOrderedSuffix",
    "FrozenGRUResidualSuffix", "build_pure_suffix", "build_residual_suffix_from_mature_g",
    "count_parameters", "verify_zero_readout_outputs",
]
