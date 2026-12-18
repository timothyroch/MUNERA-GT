"""Order-aware temporal specialist for the frozen Stage03 history tensor.

This module is additive Stage04 code.  It deliberately consumes the existing
``[node, time, feature]`` history and masks without changing Stage03 tensors or
their preprocessing.  Valid observations are compacted in their original
chronological order before packed GRU/LSTM or causally masked Transformer
execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


TemporalEncoderKind = Literal["gru", "lstm", "transformer"]


@dataclass(frozen=True, slots=True)
class OrderedTemporalEncoderConfig:
    input_dim: int
    hidden_dim: int = 128
    encoder_type: TemporalEncoderKind = "gru"
    num_layers: int = 1
    dropout: float = 0.05
    max_sequence_length: int = 12
    transformer_num_heads: int = 4
    transformer_feedforward_dim: int | None = None

    def validate(self) -> None:
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if self.encoder_type not in ("gru", "lstm", "transformer"):
            raise ValueError("encoder_type must be 'gru', 'lstm', or 'transformer'.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive.")
        if self.transformer_num_heads <= 0:
            raise ValueError("transformer_num_heads must be positive.")
        if self.hidden_dim % self.transformer_num_heads != 0:
            raise ValueError("hidden_dim must be divisible by transformer_num_heads.")
        if (
            self.transformer_feedforward_dim is not None
            and self.transformer_feedforward_dim <= 0
        ):
            raise ValueError("transformer_feedforward_dim must be positive or None.")


@dataclass(slots=True)
class OrderedTemporalEncoding:
    last_valid_state: torch.Tensor
    valid_lengths: torch.Tensor


class OrderedTemporalEncoder(nn.Module):
    """GRU/LSTM/Transformer with learned recency positions and explicit masks."""

    def __init__(self, config: OrderedTemporalEncoderConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.value_projection = nn.Linear(config.input_dim, config.hidden_dim)
        self.observed_projection = nn.Linear(
            config.input_dim,
            config.hidden_dim,
            bias=False,
        )
        # Index zero means lag 1 / the most recent historical position.
        self.lag_embedding = nn.Embedding(
            config.max_sequence_length,
            config.hidden_dim,
        )
        # Apply one identical regularization operation before every encoder.
        # PyTorch recurrent ``dropout`` is silently inactive at one layer while
        # Transformer-layer dropout is active, so using their internal knobs
        # would make the advertised one-layer comparison unfair.
        self.input_dropout = nn.Dropout(config.dropout)
        self.recurrent: nn.GRU | nn.LSTM | None = None
        self.transformer: nn.TransformerEncoder | None = None
        if config.encoder_type in ("gru", "lstm"):
            recurrent_type: type[nn.GRU] | type[nn.LSTM]
            recurrent_type = nn.GRU if config.encoder_type == "gru" else nn.LSTM
            self.recurrent = recurrent_type(
                input_size=config.hidden_dim,
                hidden_size=config.hidden_dim,
                num_layers=config.num_layers,
                batch_first=True,
                dropout=0.0,
            )
        else:
            feedforward_dim = (
                config.transformer_feedforward_dim
                if config.transformer_feedforward_dim is not None
                else 2 * config.hidden_dim
            )
            layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.transformer_num_heads,
                dim_feedforward=feedforward_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer,
                num_layers=config.num_layers,
                enable_nested_tensor=False,
            )
        self.output_norm = nn.LayerNorm(config.hidden_dim)

    @property
    def output_dim(self) -> int:
        return self.config.hidden_dim

    @property
    def transformer_feedforward_dim(self) -> int | None:
        if self.config.encoder_type != "transformer":
            return None
        return (
            self.config.transformer_feedforward_dim
            if self.config.transformer_feedforward_dim is not None
            else 2 * self.config.hidden_dim
        )

    @staticmethod
    def causal_attention_mask(
        sequence_length: int,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return ``True`` exactly where a query would attend to the future."""

        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        return torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    def architecture_dict(self) -> dict[str, int | float | str | None | bool]:
        return {
            "encoder_type": self.config.encoder_type,
            "input_dim": self.config.input_dim,
            "hidden_dim": self.config.hidden_dim,
            "num_layers": self.config.num_layers,
            "dropout": self.config.dropout,
            "dropout_policy": "shared_projected_input_dropout",
            "max_sequence_length": self.config.max_sequence_length,
            "positional_encoding": "learned_recency_lag_embedding",
            "final_state_policy": "last_valid_hidden_state",
            "transformer_num_heads": (
                self.config.transformer_num_heads
                if self.config.encoder_type == "transformer"
                else None
            ),
            "transformer_feedforward_dim": self.transformer_feedforward_dim,
            "transformer_causal_mask": self.config.encoder_type == "transformer",
        }

    def forward(
        self,
        history: torch.Tensor,
        timestep_mask: torch.Tensor,
        feature_observed_mask: torch.Tensor | None = None,
    ) -> OrderedTemporalEncoding:
        if history.ndim != 3:
            raise ValueError("history must have shape [N, T, D].")
        if timestep_mask.shape != history.shape[:2]:
            raise ValueError("timestep_mask must align with history [N, T].")
        if timestep_mask.dtype != torch.bool:
            raise ValueError("timestep_mask must use torch.bool.")
        if int(history.shape[-1]) != self.config.input_dim:
            raise ValueError(
                f"Expected history width {self.config.input_dim}, got "
                f"{int(history.shape[-1])}."
            )
        if int(history.shape[1]) > self.config.max_sequence_length:
            raise ValueError("History exceeds configured max_sequence_length.")
        if feature_observed_mask is not None:
            if feature_observed_mask.shape != history.shape:
                raise ValueError("feature_observed_mask must match history.")
            if feature_observed_mask.dtype != torch.bool:
                raise ValueError("feature_observed_mask must use torch.bool.")
            observed = feature_observed_mask.to(dtype=history.dtype)
        else:
            observed = timestep_mask.unsqueeze(-1).expand_as(history).to(
                dtype=history.dtype
            )

        lengths = timestep_mask.sum(dim=1, dtype=torch.long)
        output = history.new_zeros((int(history.shape[0]), self.output_dim))
        nonempty = torch.nonzero(lengths > 0, as_tuple=False).flatten()
        if nonempty.numel() == 0:
            return OrderedTemporalEncoding(output, lengths)

        # Compaction makes left padding, right padding, and interior masked
        # placeholders deterministic while retaining the order of valid slots.
        sequences: list[torch.Tensor] = []
        nonempty_lengths = lengths[nonempty]
        for node_index in nonempty.detach().cpu().tolist():
            valid = timestep_mask[node_index]
            values = history[node_index, valid]
            observation = observed[node_index, valid]
            length = int(values.shape[0])
            chronological_index = torch.arange(length, device=history.device)
            lag_index = (length - 1 - chronological_index).clamp(
                max=self.config.max_sequence_length - 1
            )
            encoded = (
                self.value_projection(values)
                + self.observed_projection(observation)
                + self.lag_embedding(lag_index)
            )
            encoded = self.input_dropout(encoded)
            sequences.append(encoded)

        padded = pad_sequence(sequences, batch_first=True)
        if self.config.encoder_type in ("gru", "lstm"):
            packed = pack_padded_sequence(
                padded,
                nonempty_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            assert self.recurrent is not None
            _, recurrent_state = self.recurrent(packed)
            hidden = (
                recurrent_state[0]
                if isinstance(recurrent_state, tuple)
                else recurrent_state
            )
            last = hidden[-1]
        else:
            assert self.transformer is not None
            padded_length = int(padded.shape[1])
            positions = torch.arange(padded_length, device=history.device)
            padding_mask = positions.unsqueeze(0) >= nonempty_lengths.unsqueeze(1)
            sequence_output = self.transformer(
                padded,
                mask=self.causal_attention_mask(
                    padded_length, device=history.device
                ),
                src_key_padding_mask=padding_mask,
            )
            row = torch.arange(int(nonempty.numel()), device=history.device)
            last = sequence_output[row, nonempty_lengths - 1]
        last = self.output_norm(last)
        output = output.index_copy(0, nonempty, last)
        return OrderedTemporalEncoding(output, lengths)


__all__ = (
    "OrderedTemporalEncoder",
    "OrderedTemporalEncoderConfig",
    "OrderedTemporalEncoding",
    "TemporalEncoderKind",
)
