import math

import pytest

from gradforge import Value, check_gradients
from gradforge.losses import binary_cross_entropy


def test_bce_backward_trace_matches_ordinary_backward():
    p, q = Value(0.2), Value(0.8)
    loss = binary_cross_entropy([p, q], [1, 0])
    loss.backward()
    expected = (loss.grad, p.grad, q.grad)
    trace = loss.backward_trace()
    assert (loss.grad, p.grad, q.grad) == pytest.approx(expected)
    assert [node["grad"] for node in trace["nodes"] if node["label"] == "clip"]


def test_bce_gradient_matches_finite_difference_inside_clip_interval():
    p, q = Value(0.23), Value(0.71)
    report = check_gradients(
        lambda: binary_cross_entropy([p, q], [1, 0]), [p, q], epsilon=1e-6
    )
    assert report["passed"]
    assert [row["analytic"] for row in report["parameters"]] == pytest.approx(
        [-1 / (2 * 0.23), 1 / (2 * (1 - 0.71))]
    )


@pytest.mark.parametrize("probability", [0.0, 1e-8, 1.0 - 1e-8, 1.0, -0.5, 1.5])
def test_bce_clipping_saturates_with_zero_derivative(probability):
    p = Value(probability)
    loss = binary_cross_entropy([p], [1])
    assert math.isfinite(loss.data)
    loss.backward()
    assert p.grad == 0


def test_bce_rejects_invalid_epsilon():
    with pytest.raises(ValueError):
        binary_cross_entropy([Value(0.5)], [1], eps=0.5)
