import pytest

from gradforge import Value, check_gradients


def test_finite_difference_matches_autodiff():
    x, y = Value(1.7), Value(-0.8)
    report = check_gradients(lambda: (x * y + x**2).tanh(), [x, y], epsilon=1e-5)
    assert report["passed"]
    assert report["max_absolute_error"] < 1e-7
    assert x.data == 1.7 and y.data == -0.8


def test_gradient_checker_rejects_non_scalar_objective():
    with pytest.raises(TypeError):
        check_gradients(lambda: 42, [Value(1)])


def test_gradient_checker_validates_arguments():
    x = Value(1)
    with pytest.raises(ValueError):
        check_gradients(lambda: x * x, [x, x])
    with pytest.raises(ValueError):
        check_gradients(lambda: x * x, [x], epsilon=0)


def test_gradient_checker_restores_parameters_on_error():
    x = Value(2)
    calls = 0

    def objective():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated objective failure")
        return x * x

    with pytest.raises(RuntimeError):
        check_gradients(objective, [x])
    assert x.data == 2


def test_gradient_checker_ignores_stale_unused_parameter_gradient_and_restores_state():
    x, unused = Value(2), Value(7)
    x.grad, unused.grad = 19, -4
    report = check_gradients(lambda: x * x, [x, unused])
    assert [row["analytic"] for row in report["parameters"]] == pytest.approx([4, 0])
    assert (x.data, unused.data, x.grad, unused.grad) == (2, 7, 19, -4)


def test_gradient_checker_restores_gradient_state_on_exception():
    x = Value(2)
    x.grad = 11
    calls = 0

    def objective():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated objective failure")
        return x * x

    with pytest.raises(RuntimeError):
        check_gradients(objective, [x])
    assert (x.data, x.grad) == (2, 11)
