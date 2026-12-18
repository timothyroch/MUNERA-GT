from __future__ import annotations

import torch
import pytest

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder import (
    OrderedTemporalEncoder,
    OrderedTemporalEncoderConfig,
)


def _encoder(kind: str = "gru") -> OrderedTemporalEncoder:
    torch.manual_seed(7)
    return OrderedTemporalEncoder(
        OrderedTemporalEncoderConfig(
            input_dim=2,
            hidden_dim=8,
            encoder_type=kind,
            num_layers=2,
            dropout=0.0,
            max_sequence_length=12,
        )
    ).eval()


def test_changing_timestep_order_changes_recurrent_representation() -> None:
    encoder = _encoder("gru")
    history = torch.tensor([[[1.0, 0.0], [2.0, 1.0], [4.0, 3.0]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    forward = encoder(history, mask).last_valid_state
    reversed_state = encoder(history.flip(1), mask).last_valid_state
    assert not torch.allclose(forward, reversed_state)


@pytest.mark.parametrize("kind", ("gru", "lstm", "transformer"))
def test_masked_padding_does_not_change_valid_sequence_results(kind: str) -> None:
    encoder = _encoder(kind)
    valid = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    compact_mask = torch.ones((1, 3), dtype=torch.bool)
    compact = encoder(valid, compact_mask).last_valid_state

    padded = torch.cat([torch.full((1, 2, 2), 999.0), valid], dim=1)
    padded_mask = torch.tensor([[False, False, True, True, True]])
    padded_observed = padded_mask.unsqueeze(-1).expand_as(padded)
    observed = encoder(padded, padded_mask, padded_observed).last_valid_state
    assert torch.allclose(compact, observed, atol=1.0e-6)


def test_transformer_uses_positions_and_an_explicit_causal_mask() -> None:
    encoder = _encoder("transformer")
    history = torch.tensor([[[1.0, 0.0], [2.0, 1.0], [4.0, 3.0]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    forward = encoder(history, mask).last_valid_state
    reversed_state = encoder(history.flip(1), mask).last_valid_state
    assert not torch.allclose(forward, reversed_state)
    assert torch.equal(
        encoder.causal_attention_mask(3),
        torch.tensor(
            [[False, True, True], [False, False, True], [False, False, False]]
        ),
    )
    architecture = encoder.architecture_dict()
    assert architecture["positional_encoding"] == "learned_recency_lag_embedding"
    assert architecture["transformer_causal_mask"] is True
    assert architecture["transformer_num_heads"] == 4
    assert architecture["transformer_feedforward_dim"] == 16


@pytest.mark.parametrize("kind", ("gru", "lstm", "transformer"))
def test_encoder_shape_mask_and_backward_parity(kind: str) -> None:
    encoder = _encoder(kind).train()
    history = torch.randn(4, 6, 2, requires_grad=True)
    mask = torch.tensor(
        [
            [False, False, True, True, True, True],
            [False, True, True, True, True, True],
            [True, True, True, True, True, True],
            [False, False, False, True, True, True],
        ]
    )
    output = encoder(history, mask)
    assert output.last_valid_state.shape == (4, 8)
    assert output.valid_lengths.tolist() == [4, 5, 6, 3]
    output.last_valid_state.square().mean().backward()
    assert history.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in encoder.parameters()
        if parameter.requires_grad
    )


@pytest.mark.parametrize("kind", ("gru", "lstm", "transformer"))
def test_each_encoder_can_overfit_the_same_tiny_causal_dataset(kind: str) -> None:
    torch.manual_seed(20240610)
    encoder = OrderedTemporalEncoder(
        OrderedTemporalEncoderConfig(
            input_dim=2,
            hidden_dim=16,
            encoder_type=kind,
            num_layers=1,
            dropout=0.0,
            max_sequence_length=5,
            transformer_num_heads=4,
            transformer_feedforward_dim=32,
        )
    )
    head = torch.nn.Linear(16, 1)
    history = torch.randn(10, 5, 2)
    lengths = torch.tensor([1, 2, 3, 4, 5, 5, 4, 3, 2, 1])
    positions = torch.arange(5).unsqueeze(0)
    mask = positions >= (5 - lengths).unsqueeze(1)
    # A deterministic order-sensitive target based only on valid history.
    targets = torch.stack(
        [
            0.7 * history[row, mask[row]][-1, 0]
            - 0.4 * history[row, mask[row]][0, 1]
            + 0.1 * float(lengths[row])
            for row in range(10)
        ]
    ).unsqueeze(1)
    optimizer = torch.optim.Adam(
        tuple(encoder.parameters()) + tuple(head.parameters()), lr=0.03
    )
    for _ in range(250):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(encoder(history, mask).last_valid_state)
        loss = torch.nn.functional.mse_loss(prediction, targets)
        loss.backward()
        optimizer.step()

    assert float(loss.detach().item()) < 1.0e-3
