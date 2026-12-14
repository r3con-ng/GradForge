import pytest

from gradforge import MLP, Neuron


def test_dimension_check():
    with pytest.raises(ValueError):
        Neuron(2)([1])


def test_seed():
    a, b = MLP(2, [3, 1], seed=42), MLP(2, [3, 1], seed=42)
    assert [p.data for p in a.parameters()] == [p.data for p in b.parameters()]


def test_forward_backward():
    m = MLP(2, [4, 1], seed=1)
    y = m([1, -1])
    assert len(y) == 1
    y[0].backward()
    assert any(p.grad != 0 for p in m.parameters())
