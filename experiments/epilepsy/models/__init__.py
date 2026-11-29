"""Deep models of levels 1-2 for the epilepsy study, behind one interface (ops repo shared/INTERFACES.md).

    model = build_model(name, n_chans=19, n_times=512, n_classes=2, **kw)
    logits = model(x)            # x: float32 [batch, n_chans, n_times]  ->  [batch, n_classes]
    z = model.embed(x)           # window embedding [batch, model.embed_dim]
    model.head                   # nn.Linear(embed_dim, n_classes): the part replaced for fine-tuning

Models that also use the microstate band take it as a second argument: `model(x, x_ms)`. `model.inputs`
says which bands a model reads: ("x",), ("x", "x_ms") or ("x_ms",).

Names: eegnet, deep4, shallow (level 1); hybrid, seqcnn (level 2). late_fusion is not a network (PC4's merge);
the foundation model (labram / cbramod) is PC5's models/foundation.py.
"""
from .pooling import AttentionPool, pool  # noqa: F401

LEVEL1 = ("eegnet", "deep4", "shallow")
LEVEL2 = ("hybrid", "seqcnn")
NAMES = LEVEL1 + LEVEL2
NEEDS_MAPS = ("hybrid", "seqcnn")


def build_model(name: str, n_chans: int = 19, n_times: int = 512, n_classes: int = 2, **kw):
    """Build a fresh model. kw: dropout (default 0.5); for braindecode models any of their own arguments."""
    if name == "eegnet":
        from .eegnet import EEGNet
        return EEGNet(n_chans, n_times, n_classes, **kw)
    if name in ("deep4", "shallow"):
        from .braindecode_models import BraindecodeNet
        return BraindecodeNet(name, n_chans, n_times, n_classes, **kw)
    if name == "hybrid":
        from .hybrid import Hybrid
        return Hybrid(n_chans, n_times, n_classes, **kw)
    if name == "seqcnn":
        from .seqcnn import SeqCNN
        return SeqCNN(n_chans, n_times, n_classes, **kw)
    if name in ("labram", "cbramod"):
        raise ValueError(f"{name}: the foundation model wrappers are PC5's models/foundation.py")
    if name == "late_fusion":
        raise ValueError("late_fusion averages saved probabilities in PC4's merge; it is not a network")
    raise ValueError(f"unknown model {name!r}; expected one of {NAMES}")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
