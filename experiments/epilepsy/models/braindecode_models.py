"""Deep4 and Shallow ConvNet (Schirrmeister et al. 2017) from braindecode, for 19 (or 10) x 512 at 128 Hz.

braindecode's own layers are kept as they are, with final_conv_length="auto" and braindecode's default filter
lengths. Its `final_layer` (a convolution over the whole remaining time axis, then a squeeze) is replaced by
`head = nn.Linear(embed_dim, n_classes)` on the flattened features: the same function and the same number of
parameters, but it gives every model the same embed / head split (needed for attention pooling and fine-tuning).

At 512 samples Deep4's time axis shrinks to 1 sample before the classifier (512 -> 167 -> 52 -> 14 -> 1, filter
10 and pooling 3 / 3 in every block), so the defaults work as they are; Shallow keeps 28 time steps.
"""
import torch.nn as nn

from .eegnet import SCALE

_CLASSES = {"deep4": "Deep4Net", "shallow": "ShallowFBCSPNet"}


class BraindecodeNet(nn.Module):
    inputs = ("x",)

    def __init__(self, name, n_chans=19, n_times=512, n_classes=2, dropout=0.5, **kw):
        super().__init__()
        import braindecode.models as bm
        import torch

        net = getattr(bm, _CLASSES[name])(n_chans=n_chans, n_outputs=n_classes, n_times=n_times,
                                          final_conv_length="auto", drop_prob=dropout, **kw)
        self.encoder = nn.Sequential(*[m for n, m in net.named_children() if n != "final_layer"], nn.Flatten())
        with torch.no_grad():
            was = self.encoder.training
            self.encoder.eval()
            self.embed_dim = int(self.encoder(torch.zeros(1, n_chans, n_times)).shape[1])
            self.encoder.train(was)
        self.head = nn.Linear(self.embed_dim, n_classes)
        self.bd_name = _CLASSES[name]

    def embed(self, x, x_ms=None):
        return self.encoder(x * SCALE)

    def forward(self, x, x_ms=None):
        return self.head(self.embed(x))
