"""Check optional Torch risk values and gradients against analytic expectations."""

from math import exp, fsum, log
from sys import float_info

import pytest

from finmath.training.replay import COMMISSION_GRID, RISK_AVERSION, entropic_risk


@pytest.fixture(scope="module")
def torch_risk():
    torch = pytest.importorskip("torch")
    from finmath.training.core import training_risk

    return torch, training_risk


@pytest.mark.parametrize(
    "values, expected, weights",
    [
        ([1e307], -1e307, [1.0]),
        ([-1e307], 1e307, [1.0]),
        ([1e308, 1e308], -1e308, [0.5, 0.5]),
        ([-1e308, -1e308], 1e308, [0.5, 0.5]),
        ([float_info.max, float_info.max], -float_info.max, [0.5, 0.5]),
        ([-float_info.max, -float_info.max], float_info.max, [0.5, 0.5]),
        ([-float_info.max, float_info.max], float_info.max, [1.0, 0.0]),
        ([float_info.max, 0.0], -log(2) / RISK_AVERSION, [0.0, 1.0]),
    ],
)
def test_torch_risk_preserves_extreme_values_and_gradients(torch_risk, values, expected, weights):
    torch, risk = torch_risk
    pnl = torch.tensor([values] * len(COMMISSION_GRID), dtype=torch.float64, requires_grad=True)

    result = risk(pnl)
    assert float(result.detach()) == pytest.approx(expected)
    result.backward()

    expected_gradient = torch.tensor(
        [[-weight / len(COMMISSION_GRID) for weight in weights]] * len(COMMISSION_GRID),
        dtype=torch.float64,
    )
    torch.testing.assert_close(pnl.grad, expected_gradient, rtol=1e-14, atol=1e-15)


def test_torch_risk_matches_scalar_risk_and_analytic_gradient(torch_risk):
    torch, risk = torch_risk
    values = [[0.0, 0.01, 0.02], [-0.02, -0.01, 0.03], [0.0] * 3, [-1.0, 0.0, 1.0], [0.2] * 3]
    pnl = torch.tensor(values, dtype=torch.float64, requires_grad=True)

    result = risk(pnl)
    assert float(result.detach()) == pytest.approx(
        entropic_risk(dict(zip(COMMISSION_GRID, values, strict=True)))
    )
    result.backward()

    weights = [[exp(-RISK_AVERSION * value) for value in row] for row in values]
    expected_gradient = torch.tensor(
        [[-weight / fsum(row) / len(COMMISSION_GRID) for weight in row] for row in weights],
        dtype=torch.float64,
    )
    torch.testing.assert_close(pnl.grad, expected_gradient, rtol=1e-14, atol=1e-15)
    assert torch.autograd.gradcheck(risk, (pnl.detach().requires_grad_(),))
