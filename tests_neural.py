"""Checks for src/prep.py, src/models.py and src/train.py."""
import numpy as np
import torch

from src.missing import drop_points
from src.models import MODELS, build_model, count_params
from src.prep import Normaliser, time_gaps, to_tensors
from src.train import evaluate, train_model

rng = np.random.default_rng(0)

# Short series are padded with their last point.
values = [rng.normal(size=(3, 5)), rng.normal(size=(3, 8))]
times = [np.linspace(0, 1, 5), np.linspace(0, 1, 8)]
d = to_tensors(values, times, [0, 1], time_scale=7)
assert d.x.shape == (2, 8, 3) and d.t.shape == (2, 8)
assert d.lengths.tolist() == [5, 8]
assert torch.allclose(d.x[0, 5:], d.x[0, 4].expand(3, 3))
# One original step = 1; padding adds gaps of 0.
assert torch.allclose(time_gaps(d.t)[1, 1:], torch.ones(7))
assert torch.all(time_gaps(d.t)[0, 5:] == 0)

# After normalising: mean 0, std 1 per channel.
X = rng.normal(loc=5, scale=3, size=(20, 2, 30))
norm = Normaliser().fit(list(X))
Z = np.concatenate(norm.transform(list(X)), axis=1)
assert np.allclose(Z.mean(1), 0, atol=1e-8) and np.allclose(Z.std(1), 1, atol=1e-6)

for name in MODELS:
    torch.manual_seed(0)
    model = build_model(name, n_channels=3, n_classes=2, hidden=16)
    assert count_params(model) > 0

    # Output shape.
    scores = model(d.x, d.t, d.lengths)
    assert scores.shape == (2, 2)

    # Padding does not change the result.
    alone = to_tensors(values[:1], times[:1], [0], time_scale=7)
    assert torch.allclose(model(alone.x, alone.t, alone.lengths)[0], scores[0], atol=1e-5)

    # The model can learn 10 examples by heart.
    Xs = rng.normal(size=(10, 3, 20))
    ys = np.arange(10) % 2
    v, t = drop_points(Xs, 0.3, seed=0)
    small = to_tensors(v, t, ys, time_scale=19)
    model = build_model(name, n_channels=3, n_classes=2, hidden=32)
    train_model(model, small, small, epochs=300, patience=300, lr=1e-2, batch_size=10)
    _, pred = evaluate(model, small)
    assert (pred == ys).all(), f"{name} could not fit 10 examples"

# CfC: different time gaps give a different output.
torch.manual_seed(0)
cfc = build_model("CfC", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(4, 6, 3)
lengths = torch.full((4,), 6)
even = torch.arange(6.0).expand(4, 6)
uneven = torch.tensor([0.0, 1, 4, 5, 9, 10]).expand(4, 6)
assert not torch.allclose(cfc(x, even, lengths), cfc(x, uneven, lengths))

# CfC: a batch gives the same output as one series at a time.
torch.manual_seed(0)
cfc = build_model("CfC", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(16, 6, 3)
t = torch.cumsum(torch.rand(16, 6) * 3, dim=1)
lengths = torch.full((16,), 6)
together = cfc(x, t, lengths)
one_by_one = torch.cat([cfc(x[i:i + 1], t[i:i + 1], lengths[i:i + 1]) for i in range(16)])
assert torch.allclose(together, one_by_one, atol=1e-5)

# Neural CDE: different time gaps give a different output.
torch.manual_seed(0)
cde = build_model("NeuralCDE", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(4, 6, 3)
lengths = torch.full((4,), 6)
assert not torch.allclose(cde(x, even, lengths), cde(x, uneven, lengths))

# Neural CDE: a path that does not move leaves the state unchanged.
flat_x = x[:, :1].expand(4, 6, 3)
flat_t = torch.zeros(4, 6)
start_only = cde(x[:, :1], flat_t[:, :1], torch.ones(4, dtype=torch.long))
assert torch.allclose(cde(flat_x, flat_t, lengths), start_only, atol=1e-5)

# Neural CDE: a gap of 4 with sub-steps = filling in 3 points on the line.
torch.manual_seed(0)
cde = build_model("NeuralCDE", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(2, 2, 3)
t = torch.tensor([[0.0, 4.0], [0.0, 4.0]])
w = torch.linspace(0, 1, 5).view(1, 5, 1)
x_fine = x[:, :1] + w * (x[:, 1:] - x[:, :1])
t_fine = torch.arange(5.0).expand(2, 5)
sub = cde(x, t, torch.full((2,), 2))
cde.max_step = None
fine = cde(x_fine, t_fine, torch.full((2,), 5))
assert torch.allclose(sub, fine, atol=1e-5)
assert not torch.allclose(sub, cde(x, t, torch.full((2,), 2)))
cde.max_step = 1.0

# Neural CDE: a batch gives the same output as one series at a time
# (whole-number times with different gaps, as after removing points).
x = torch.randn(16, 6, 3)
t = torch.cumsum(torch.randint(1, 4, (16, 6)).float(), dim=1)
lengths = torch.full((16,), 6)
together = cde(x, t, lengths)
one_by_one = torch.cat([cde(x[i:i + 1], t[i:i + 1], lengths[i:i + 1]) for i in range(16)])
assert torch.allclose(together, one_by_one, atol=1e-5)

# Neural CDE: in a batch with different gaps, every series gets the same
# result as when its missing points are filled in on the line.
def fill_in(xi, ti):
    """Points of the straight-line path at every whole-number time."""
    grid = torch.arange(int(ti[0]), int(ti[-1]) + 1, dtype=ti.dtype)
    cols = [np.interp(grid.numpy(), ti.numpy(), xi[:, c].numpy()) for c in range(xi.shape[1])]
    return torch.tensor(np.stack(cols, axis=1), dtype=xi.dtype), grid

cde.max_step = 1.0
for i in range(4):
    xf, tf = fill_in(x[i], t[i])
    cde.max_step = None
    filled = cde(xf[None], tf[None], torch.tensor([len(tf)]))
    cde.max_step = 1.0
    assert torch.allclose(together[i], filled[0], atol=1e-4)

# LTC: uses the time gaps, no NaN, and a batch = one series at a time.
torch.manual_seed(0)
ltc = build_model("LTC", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(4, 6, 3)
lengths = torch.full((4,), 6)
assert not torch.allclose(ltc(x, even, lengths), ltc(x, uneven, lengths))
assert torch.isfinite(ltc(x, even, lengths)).all()
x = torch.randn(16, 6, 3)
t = torch.cumsum(torch.rand(16, 6) * 3 + 1, dim=1)
lengths = torch.full((16,), 6)
together = ltc(x, t, lengths)
one_by_one = torch.cat([ltc(x[i:i + 1], t[i:i + 1], lengths[i:i + 1]) for i in range(16)])
assert torch.allclose(together, one_by_one, atol=1e-5)

# GRU without the time-gap channel (control): ignores the times completely,
# but padding still does not change the result.
torch.manual_seed(0)
nodt = build_model("GRU_noDT", n_channels=3, n_classes=2, hidden=16)
x = torch.randn(4, 6, 3)
lengths = torch.full((4,), 6)
assert torch.allclose(nodt(x, even, lengths), nodt(x, uneven, lengths))
assert count_params(nodt) < count_params(build_model("GRU", 3, 2, hidden=16))
scores = nodt(d.x, d.t, d.lengths)
alone = to_tensors(values[:1], times[:1], [0], time_scale=7)
assert torch.allclose(nodt(alone.x, alone.t, alone.lengths)[0], scores[0], atol=1e-5)

# Series of different lengths: prepare() gives back original steps, so with
# nothing removed every gap is 1, whatever the length of the series.
from experiments.exp03_neural import prepare
rng = np.random.default_rng(0)
X_var = [rng.normal(size=(2, n)) for n in (5, 9, 12, 7, 5, 9, 12, 7, 6, 10)]
y_var = np.array([0, 1] * 5)
fit, val, test = prepare(X_var, y_var, X_var[:4], y_var[:4], 0.0, 0)
for part in (fit, val, test):
    for ti, k in zip(part.t, part.lengths):
        assert torch.allclose(torch.diff(ti[:k]), torch.ones(k - 1))
# With points removed, the times stay whole original steps.
fit, _, _ = prepare(X_var, y_var, X_var[:4], y_var[:4], 0.5, 0)
assert torch.allclose(fit.t, fit.t.round(), atol=1e-4)

# Time unit: rescale_time multiplies the times (and so every gap); LTC's gap
# clamp follows the unit, so it still only changes the first point.
from src.prep import rescale_time
assert rescale_time(fit, 1.0) is fit
fit_s = rescale_time(fit, 0.1)
assert torch.allclose(fit_s.t, fit.t * 0.1) and fit_s.x is fit.x
assert build_model("LTC", 3, 2, hidden=16, time_scale=0.1).min_gap == 0.1
assert build_model("LTC", 3, 2, hidden=16).min_gap == 1.0
# The Neural CDE keeps one solver step per original step in any time unit.
cde_s = build_model("NeuralCDE", 3, 2, hidden=16, time_scale=0.1)
assert cde_s.max_step == 0.1 and build_model("NeuralCDE", 3, 2, hidden=16).max_step == 1.0
assert cde_s.on_grid(torch.zeros(1, 4, 4), torch.tensor([[0.0, 0.1, 0.3, 0.4]]),
                     torch.tensor([4])).shape[1] == 5

print("neural-model checks passed")
