"""Deep models of levels 1-2 for the epilepsy study, behind one interface (ops repo shared/INTERFACES.md).

    model = build_model(name, n_chans=19, n_times=512, n_classes=2, **kw)
    logits = model(x)            # x: float32 [batch, n_chans, n_times]  ->  [batch, n_classes]
    z = model.embed(x)           # window embedding [batch, model.embed_dim]
    model.head                   # nn.Linear(embed_dim, n_classes): the part replaced for fine-tuning

Models that also use the microstate band take it as a second argument: `model(x, x_ms)`. `model.inputs`
says which bands a model reads: ("x",), ("x", "x_ms") or ("x_ms",).

Names: eegnet, deep4, shallow (level 1); hybrid, seqcnn (level 2); labram, cbramod (level 3, built by PC5's
models/foundation.py; they take x in microvolts per `in_uv`); labram_ms (Study 2, 6 Dec: LaBraM + a microstate
branch, models/foundation.LabramMS; reads x and x_ms, needs the study-template maps). late_fusion is not a network
(PC4's merge).
"""
from .pooling import AttentionPool, pool  # noqa: F401

LEVEL1 = ("eegnet", "deep4", "shallow")
LEVEL2 = ("hybrid", "seqcnn")
NAMES = LEVEL1 + LEVEL2
NEEDS_MAPS = ("hybrid", "seqcnn", "labram_ms")
FOUNDATION = ("labram", "cbramod")   # level 3 (labram chosen 3 Dec); routed to PC5's models/foundation.py
# models fine-tuned with the foundation recipe in train.py (published weights / stage 1 / random start; head-only
# epochs, then the whole network): the wrappers above plus Study 2's labram_ms (6 Dec)
FOUNDATION_RECIPE = FOUNDATION + ("labram_ms",)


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
    if name == "labram_ms":
        from .foundation import build_labram_ms
        return build_labram_ms(n_chans, n_times, n_classes, **kw)
    if name in FOUNDATION:
        # PC5's wrappers (models/foundation.py). kw there: pretrained, in_uv, amp, ... (not `dropout`, which means
        # CBraMod's internal dropout and keeps the authors' 0.1 unless given explicitly)
        from .foundation import build_model as build_foundation
        return build_foundation(name, n_chans, n_times, n_classes, **kw)
    if name == "late_fusion":
        raise ValueError("late_fusion averages saved probabilities in PC4's merge; it is not a network")
    raise ValueError(f"unknown model {name!r}; expected one of {NAMES}")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
