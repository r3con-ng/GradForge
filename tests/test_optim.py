from gradforge import SGD, Adam, Value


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
