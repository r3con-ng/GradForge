import math

import pytest

from gradforge import Value


def test_arithmetic():
    a, b = Value(2), Value(3)
    (a * b + a).backward()
    assert a.grad == pytest.approx(4)
    assert b.grad == pytest.approx(2)


def test_math_ops():
    x = Value(0.7)
    (x.exp() + x.log() + x.tanh() + x.sigmoid() + x.relu()).backward()
    s = 1 / (1 + math.exp(-0.7))
    assert x.grad == pytest.approx(
        math.exp(0.7) + 1 / 0.7 + 1 - math.tanh(0.7) ** 2 + s * (1 - s) + 1
    )


def test_division_power():
    x = Value(4)
    y = x / 2 + x**2
    y.backward()
    assert y.data == pytest.approx(18)
    assert x.grad == pytest.approx(8.5)


def test_backward_reset():
    x = Value(3)
    y = x * x
    y.backward()
    y.backward()
    assert x.grad == pytest.approx(6)


def test_backward_without_reset_accumulates_fresh_passes():
    x = Value(3)
    y = x * x
    y.backward()
    y.backward(reset=False)
    assert (y.grad, x.grad) == pytest.approx((2, 12))


def test_backward_without_reset_accumulates_shared_input_once_per_path():
    x = Value(2)
    left, right = x * 3, x * 5
    out = left + right
    out.backward()
    out.backward(reset=False)
    assert (out.grad, left.grad, right.grad, x.grad) == pytest.approx((2, 2, 2, 16))


def test_deep_graph():
    x = Value(1)
    for _ in range(2500):
        x = x + 1
    x.backward()
    assert x.data == 2501


def test_domain_errors():
    with pytest.raises(ZeroDivisionError):
        Value(1) / 0
    with pytest.raises(ValueError):
        Value(-1).log()
    with pytest.raises(TypeError):
        Value(2) ** Value(3)
