import pytest

from gradforge import SGD, Adam, Momentum, Value


def test_sgd():
    p = Value(2)
    p.grad = 3
    SGD([p], lr=0.1).step()
    assert p.data == 1.7


def test_adam():
    p = Value(2)
    o = Adam([p], lr=0.1)
    p.grad = 1
    o.step()
    assert p.data < 2


def test_momentum_two_steps_match_recurrence():
    p = Value(2)
    optimizer = Momentum([p], lr=0.1, momentum=0.5)
    p.grad = 2
    optimizer.step()
    p.grad = 4
    optimizer.step()
    assert optimizer.velocity == pytest.approx([5])
    assert p.data == pytest.approx(1.3)


def test_adam_bias_correction_matches_first_step():
    p = Value(2)
    optimizer = Adam([p], lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
    p.grad = 2
    optimizer.step()
    assert optimizer.m == pytest.approx([0.2])
    assert optimizer.v == pytest.approx([0.004])
    assert p.data == pytest.approx(1.9, abs=1e-8)
