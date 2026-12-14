from gradforge import MLP, Adam
from gradforge.losses import mse

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [0, 1, 1, 0]
model = MLP(2, [4, 1], seed=7)
opt = Adam(model.parameters(), lr=0.03)
for epoch in range(1200):
    losses = [mse(model(x), [y]) for x, y in zip(xs, ys, strict=True)]
    loss = sum(losses, losses[0] * 0) / len(losses)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 200 == 0:
        print(f"epoch={epoch} loss={loss.data:.5f}")
for x in xs:
    print(x, "->", round(model(x)[0].data, 3))
