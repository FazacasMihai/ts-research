"""Neural classifiers.

Every model is called as model(x, t, lengths) and returns class scores
of shape (n, n_classes).
"""
import torch
from ncps.torch import CfCCell, LTCCell
from ncps.wirings import FullyConnected
from torch import nn

from .prep import time_gaps


def last_valid(seq, lengths):
    """Pick the output at the last real (not padded) step."""
    idx = (lengths - 1).clamp(min=0)
    return seq[torch.arange(seq.shape[0], device=seq.device), idx]


class RNNClassifier(nn.Module):
    """GRU or LSTM. The time gap is given as an extra input channel
    (use_gaps=False leaves it out: the control model that does not see time)."""

    def __init__(self, n_channels, n_classes, hidden=64, cell="gru", use_gaps=True):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.use_gaps = use_gaps
        self.rnn = rnn(n_channels + int(use_gaps), hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, t, lengths):
        inputs = torch.cat([x, time_gaps(t).unsqueeze(-1)], dim=-1) if self.use_gaps else x
        out, _ = self.rnn(inputs)
        return self.head(last_valid(out, lengths))


class CfCClassifier(nn.Module):
    """CfC (Hasani et al. 2022). The time gap goes into the cell's equations.

    We loop over the ncps cell ourselves: the ncps CfC wrapper mixes up the
    shape of the time gaps when a batch has more than one series.
    backbone_units = hidden keeps the size close to GRU / LSTM.
    """

    def __init__(self, n_channels, n_classes, hidden=64, backbone_units=None):
        super().__init__()
        self.hidden = hidden
        self.cell = CfCCell(n_channels, hidden, mode="default",
                            backbone_units=backbone_units or hidden, backbone_layers=1)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, t, lengths):
        gaps = time_gaps(t)
        h = x.new_zeros(x.shape[0], self.hidden)
        states = []
        for step in range(x.shape[1]):
            h, _ = self.cell(x[:, step], h, gaps[:, step:step + 1])
            states.append(h)
        return self.head(last_valid(torch.stack(states, dim=1), lengths))


class LTCClassifier(nn.Module):
    """LTC (Hasani et al. 2021). Each step runs a small ODE for the time gap.

    Same cell loop as CfC, for the same reason. A gap of 0 gives NaN in the
    cell, so gaps are at least min_gap = 1 (this only changes the first point).
    Padded steps keep the old state.
    """

    def __init__(self, n_channels, n_classes, hidden=64, ode_unfolds=6, min_gap=1.0):
        super().__init__()
        self.hidden, self.min_gap = hidden, min_gap
        self.cell = LTCCell(FullyConnected(hidden), n_channels, ode_unfolds=ode_unfolds,
                            implicit_param_constraints=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, t, lengths):
        gaps = time_gaps(t).clamp(min=self.min_gap)
        h = x.new_zeros(x.shape[0], self.hidden)
        for step in range(x.shape[1]):
            _, new_h = self.cell(x[:, step], h, gaps[:, step:step + 1])
            real = (step < lengths).unsqueeze(-1)
            h = torch.where(real, new_h, h)
        return self.head(h)


class CDEFunc(nn.Module):
    """f(z) in dz = f(z) dX: a small network giving a (hidden x channels) matrix."""

    def __init__(self, in_channels, hidden):
        super().__init__()
        self.in_channels, self.hidden = in_channels, hidden
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden * in_channels))

    def forward(self, s, z):
        return torch.tanh(self.net(z)).view(z.shape[0], self.hidden, self.in_channels)


class NeuralCDEClassifier(nn.Module):
    """Neural CDE (Kidger et al. 2020): dz = f(z) dX.

    X joins the points (with time as an extra channel) by straight lines.
    The whole batch is solved on one time grid 0, s, 2s, ... (s = max_step),
    with one RK4 step per grid interval. When the observation times lie on
    that grid (true here: kept points keep their original whole-number
    times), a gap of length g gets g / s steps, as many as the points it
    replaces. Before the first and after the last point the path is flat,
    so the state does not move. max_step=None gives one step per segment.
    We don't use torchcde.cdeint, because at a data point it takes the
    slope of the previous segment, so padding would change the result.
    """

    def __init__(self, n_channels, n_classes, hidden=64, max_step=1.0):
        super().__init__()
        self.max_step = max_step
        self.initial = nn.Linear(n_channels + 1, hidden)
        self.func = CDEFunc(n_channels + 1, hidden)
        self.head = nn.Linear(hidden, n_classes)

    def rk4(self, z, dX):
        """One RK4 step along a straight piece with increment dX."""
        dX = dX.unsqueeze(-1)

        def g(z):
            return (self.func(None, z) @ dX).squeeze(-1)

        k1 = g(z)
        k2 = g(z + k1 / 2)
        k3 = g(z + k2 / 2)
        k4 = g(z + k3)
        return z + (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def forward(self, x, t, lengths):
        path = torch.cat([t.unsqueeze(-1), x], dim=-1)
        z = self.initial(path[:, 0])
        if path.shape[1] > 1:
            if self.max_step is None:
                steps = torch.diff(path, dim=1)  # padded segments are 0
            else:
                steps = torch.diff(self.on_grid(path, t, lengths), dim=1)
            for dX in steps.unbind(dim=1):
                z = self.rk4(z, dX)
        return self.head(z)

    def on_grid(self, path, t, lengths):
        """The piecewise-linear path at the times 0, s, 2s, ... (n, G, d)."""
        n, _, d = path.shape
        end = int(torch.ceil(t.max() / self.max_step - 1e-6).item())
        grid = torch.arange(end + 1, dtype=t.dtype, device=t.device) * self.max_step
        # Segment of each grid time, kept inside the real (not padded) points.
        idx = torch.searchsorted(t.contiguous(), grid.expand(n, -1).contiguous(),
                                 right=True) - 1
        last = (lengths - 2).clamp(min=0).unsqueeze(1).to(idx.device)
        idx = torch.minimum(idx.clamp(min=0), last)
        t0, t1 = torch.gather(t, 1, idx), torch.gather(t, 1, idx + 1)
        span = t1 - t0
        w = torch.where(span > 0, (grid - t0) / span.clamp(min=1e-12),
                        torch.zeros_like(span)).clamp(0, 1).unsqueeze(-1)
        p0 = torch.gather(path, 1, idx.unsqueeze(-1).expand(-1, -1, d))
        p1 = torch.gather(path, 1, (idx + 1).unsqueeze(-1).expand(-1, -1, d))
        return p0 + w * (p1 - p0)


def build_model(name, n_channels, n_classes, hidden=64, time_scale=1.0):
    """time_scale = length of one original step in model time units (see
    prep.rescale_time). LTC: the gap clamp is one step. Neural CDE: one solver
    step per original step, so the solver does not get coarser when the time
    unit changes."""
    if name == "GRU":
        return RNNClassifier(n_channels, n_classes, hidden, cell="gru")
    if name == "GRU_noDT":
        return RNNClassifier(n_channels, n_classes, hidden, cell="gru", use_gaps=False)
    if name == "LSTM":
        return RNNClassifier(n_channels, n_classes, hidden, cell="lstm")
    if name == "CfC":
        return CfCClassifier(n_channels, n_classes, hidden)
    if name == "NeuralCDE":
        return NeuralCDEClassifier(n_channels, n_classes, hidden, max_step=time_scale)
    if name == "LTC":
        return LTCClassifier(n_channels, n_classes, hidden, min_gap=time_scale)
    raise ValueError(f"unknown model {name}")


MODELS = ["GRU", "LSTM", "CfC", "NeuralCDE", "LTC"]
# Control model, not tuned on its own: it uses the settings chosen for TUNED_AS[name].
CONTROL_MODELS = ["GRU_noDT"]
TUNED_AS = {"GRU_noDT": "GRU"}


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
