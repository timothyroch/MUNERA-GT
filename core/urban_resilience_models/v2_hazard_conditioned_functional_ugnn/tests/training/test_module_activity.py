from __future__ import annotations

import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.module_activity import (
    ActivityModuleSpec,
    ModuleActivityProbe,
    gradient_cosine_similarity,
)


class _RichModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)

    def forward(self, values):
        return self.linear(values)

    def forward_with_run(self, values):
        # Deliberately bypass nn.Module.__call__, as mature UGNN orchestration does.
        return self.forward(values)


def test_activity_probe_detects_direct_rich_method_and_nonzero_gradient() -> None:
    module = _RichModule()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    with ModuleActivityProbe(
        (ActivityModuleSpec("rich", module, rich_methods=("forward_with_run",)),)
    ) as probe:
        output = module.forward_with_run(torch.tensor([[1.0, 2.0]]))
        output.square().sum().backward()
    row = probe.report(optimizer=optimizer)[0]

    assert row["forward_fired"] is True
    assert row["forward_call_count"] == 1
    assert abs(row["output_norm"] - float(output.detach().norm().item())) < 1.0e-6
    assert row["optimizer_included"] is True
    assert row["gradient_norm"] > 0.0
    assert row["status"] == "active_nonzero_gradient"


def test_activity_probe_labels_called_zero_gradient_without_false_activity() -> None:
    module = _RichModule()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    with ModuleActivityProbe((ActivityModuleSpec("gated", module),)) as probe:
        output = module(torch.ones(1, 2)) * 0.0
        output.sum().backward()
    row = probe.report(optimizer=optimizer)[0]
    assert row["forward_fired"] is True
    assert row["gradient_norm"] == 0.0
    assert row["status"] == "called_optimizer_included_zero_gradient"


def test_gradient_cosine_matches_transparent_two_parameter_reference() -> None:
    parameters = nn.ParameterList(
        [nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(2.0))]
    )
    first = parameters[0] + parameters[1]  # gradient [1, 1]
    second = parameters[0] - parameters[1]  # gradient [1, -1]
    aligned = 2.0 * first  # gradient [2, 2]
    cosine = gradient_cosine_similarity(
        {"first": first, "second": second, "aligned": aligned},
        tuple(parameters),
    )
    assert abs(cosine["first"]["second"]) < 1.0e-7
    assert abs(cosine["first"]["aligned"] - 1.0) < 1.0e-7
