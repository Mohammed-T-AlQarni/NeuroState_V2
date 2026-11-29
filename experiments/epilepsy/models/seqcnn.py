"""Microstate sequence CNN: the microstate branch of MicroStateNet alone (use_eeg=False), on one-hot A-D labels,
as in the follow-up study (experiments/seqcnn_curve.py: --ms-input onehot). Labels = argmax of the 4
|spatial correlation| traces of x_ms against the fold's maps (`set_maps`), no segment smoothing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models import MicroStateNet

from .hybrid import MapsMixin, corr_traces


class SeqCNN(MapsMixin, nn.Module):
    inputs = ("x_ms",)

    def __init__(self, n_chans=19, n_times=512, n_classes=2, dropout=0.5):
        super().__init__()
        self.net = MicroStateNet(n_chans, n_times, n_classes, use_ms=True, use_eeg=False, dropout=dropout)
        self.embed_dim = self.net.ms.out_dim
        self._init_maps(n_chans)

    @property
    def head(self):
        return self.net.head

    def embed(self, x, x_ms=None):
        # called as model(x_ms) or model(x, x_ms): the microstate band is the last argument given
        x_ms = x if x_ms is None else x_ms
        self._check_maps()
        onehot = F.one_hot(corr_traces(x_ms, self.maps).argmax(1), 4).permute(0, 2, 1).float()
        return self.net.ms(onehot)

    def forward(self, x, x_ms=None):
        return self.head(self.embed(x, x_ms))
