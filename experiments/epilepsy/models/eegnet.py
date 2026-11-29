"""EEGNet: a thin wrapper around experiments/models.py MicroStateNet(use_ms=False), unchanged."""
import torch.nn as nn

from experiments.models import MicroStateNet

# Fixed amplitude scaling of the microvolt package, as experiments/run_experiment.py (SCALE = 1 / 50):
# no data-dependent normalisation, so nothing leaks from test patients.
SCALE = 1 / 50.0


class EEGNet(nn.Module):
    inputs = ("x",)

    def __init__(self, n_chans=19, n_times=512, n_classes=2, dropout=0.5):
        super().__init__()
        self.net = MicroStateNet(n_chans, n_times, n_classes, use_ms=False, dropout=dropout)
        self.embed_dim = self.net.eeg.out_dim

    @property
    def head(self):
        return self.net.head

    def embed(self, x, x_ms=None):
        return self.net.eeg(x * SCALE)

    def forward(self, x, x_ms=None):
        return self.head(self.embed(x))
