"""Optional reference tests; install the 'torch' extra to run them."""

import pytest

torch = pytest.importorskip("torch")
from gradforge import Value


@pytest.mark.parametrize("x_value", [-1.2, 0.2, 1.7])
def test_tanh_gradient_matches_pytorch(x_value):
    x = Value(x_value)
    y = (x.exp() / (x.exp() + 1)).tanh()
    y.backward()

    tx = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
    ty = (torch.exp(tx) / (torch.exp(tx) + 1)).tanh()
    ty.backward()
    assert y.data == pytest.approx(ty.item(), rel=1e-10, abs=1e-10)
    assert x.grad == pytest.approx(tx.grad.item(), rel=1e-9, abs=1e-9)
