"""Hybrid: experiments/models.py MicroStateNet(use_ms=True), EEGNet branch + microstate CNN branch.

Its microstate input is the 4 |spatial correlation| traces of the x_ms band (2-20 Hz) against 4 maps fitted on
the TRAINING patients of the fold (experiments/microstates.py). The maps come from outside (`set_maps(maps)`,
array [4, n_chans]); this module never fits maps. The traces are computed on the GPU, per batch, exactly as
microstates.corr_sequence: common-average each sample and each map, unit length, |dot product|.
"""
import numpy as np
import torch
import torch.nn as nn

from experiments.models import MicroStateNet

from .eegnet import SCALE


def corr_traces(x_ms, maps):
    """x_ms: [batch, C, T], maps: [4, C] -> [batch, 4, T] of |spatial correlation| (microstates.corr_sequence)."""
    m = maps - maps.mean(dim=1, keepdim=True)
    m = m / (m.norm(dim=1, keepdim=True) + 1e-12)
    v = x_ms - x_ms.mean(dim=1, keepdim=True)
    v = v / (v.norm(dim=1, keepdim=True) + 1e-12)
    return torch.einsum("kc,bct->bkt", m, v).abs()


class MapsMixin:
    """Holds the fold's 4 microstate maps as a buffer (saved with the model, never trained)."""

    def _init_maps(self, n_chans):
        self.register_buffer("maps", torch.zeros(4, n_chans))
        self.maps_set = False

    def set_maps(self, maps):
        maps = torch.as_tensor(np.asarray(maps, dtype=np.float32))
        if maps.shape != self.maps.shape:
            raise ValueError(f"maps must be {tuple(self.maps.shape)}, got {tuple(maps.shape)}")
        self.maps.copy_(maps.to(self.maps.device))
        self.maps_set = True
        return self

    def _check_maps(self):
        if not self.maps_set:
            raise RuntimeError("call set_maps(maps) with the fold's training-patient maps first")


class Hybrid(MapsMixin, nn.Module):
    inputs = ("x", "x_ms")

    def __init__(self, n_chans=19, n_times=512, n_classes=2, dropout=0.5):
        super().__init__()
        self.net = MicroStateNet(n_chans, n_times, n_classes, use_ms=True, dropout=dropout)
        self.embed_dim = self.net.eeg.out_dim + self.net.ms.out_dim
        self._init_maps(n_chans)

    @property
    def head(self):
        return self.net.head

    def embed(self, x, x_ms):
        self._check_maps()
        return torch.cat([self.net.eeg(x * SCALE), self.net.ms(corr_traces(x_ms, self.maps))], dim=1)

    def forward(self, x, x_ms):
        return self.head(self.embed(x, x_ms))
