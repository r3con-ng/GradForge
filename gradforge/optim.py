"""SGD, Momentum, and Adam optimizers."""

from collections.abc import Iterable

from gradforge.engine import Value


class Optimizer:
    def __init__(self, parameters: Iterable[Value], lr=0.01):
        self.parameters = list(parameters)
        if lr <= 0:
            raise ValueError("Learning rate must be positive")
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0


class SGD(Optimizer):
    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad


class Momentum(Optimizer):
    def __init__(self, parameters, lr=0.01, momentum=0.9):
        super().__init__(parameters, lr)
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0,1)")
        self.momentum, self.velocity = momentum, [0.0 for _ in self.parameters]

    def step(self):
        for i, p in enumerate(self.parameters):
            self.velocity[i] = self.momentum * self.velocity[i] + p.grad
            p.data -= self.lr * self.velocity[i]


class Adam(Optimizer):
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(parameters, lr)
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or eps <= 0:
            raise ValueError("Invalid Adam hyperparameters")
        self.beta1, self.beta2, self.eps, self.t = beta1, beta2, eps, 0
        self.m, self.v = [0.0 for _ in self.parameters], [0.0 for _ in self.parameters]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * p.grad**2
            mh = self.m[i] / (1 - self.beta1**self.t)
            vh = self.v[i] / (1 - self.beta2**self.t)
            p.data -= self.lr * mh / (vh**0.5 + self.eps)
