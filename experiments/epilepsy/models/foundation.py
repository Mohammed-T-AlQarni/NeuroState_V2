"""Foundation-model wrappers (owner: PC5): LaBraM (Jiang et al., ICLR 2024) and CBraMod (Wang et al., ICLR 2025).

Same interface as the other deep models (shared/INTERFACES.md, PC2's models/):

    model = build_model("labram" | "cbramod", n_chans=19, n_times=512, n_classes=2, **kw)
    logits = model(x)      # x: float32 [batch, n_chans, n_times] in microvolts, 128 Hz -> float32 [batch, n_classes]
    z = model.embed(x)     # float32 [batch, model.embed_dim];  model.head(z) == model(x) in eval mode
    model.head             # nn.Linear(embed_dim, n_classes), new for every fine-tuning
    model.inputs           # ("x",): the 1-40 Hz band only

What the wrapper does before the encoder (always float32, no trainable parameters):
  1. scales to the unit both models were pretrained in, 100 uV ("unit 0.1 mV" in both papers);
     `in_uv` = microvolts per input unit (1.0 when x is in microvolts; 50.0 if the caller already divided by 50);
  2. resamples 128 -> 200 Hz with a fixed polyphase FIR filter (scipy.signal.resample_poly, up 25 / down 16,
     stored as a [n_times, n_out] matrix, so 512 samples -> 800);
  3. cuts 1-s patches of 200 samples: [batch, n_chans, n_seconds, 200];
  4. LaBraM: each electrode name selects its learned position embedding (the authors' `standard_1020` list; TUH
     names T3 T4 T5 T6, as in the authors' TUAB / TUEV code). CBraMod has no electrode embedding, but its
     positional encoding is a convolution across channels, so channels are put into its pretraining order.
The encoder then runs under bf16 autocast when `amp` is True and the input is on CUDA; outputs are float32.
`model.precision` ("bf16-mixed" / "fp32") and `model.config` / `model.pretrained_info` go into results.json.

Pretrained weights are local files under NS_WORKSPACE (never in git; `NS_FM_WEIGHTS` overrides the folder),
checked against the SHA-256 in WEIGHTS and loaded with torch.load(weights_only=True). Get them with
`python -m experiments.epilepsy.models.foundation --where` (prints the folder, URLs and checksums).

The encoder code is adapted from the authors' repositories (both MIT licence; notices kept below), reduced to the
fine-tuning path with the authors' fine-tuning settings, without the timm / einops dependencies. Parameter names
are unchanged, so the official files load without renaming.
"""
# ---------------------------------------------------------------------------------------------------------------
# LaBraM parts adapted from https://github.com/935963004/LaBraM (modeling_finetune.py, utils.py):
#   MIT License, Copyright (c) 2024 Weibang Jiang
# CBraMod parts adapted from https://github.com/wjq-learning/CBraMod (models/cbramod.py, criss_cross_transformer.py):
#   MIT License, Copyright (c) 2025 Jiquan Wang
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
# to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
# copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
# SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
# ---------------------------------------------------------------------------------------------------------------
import argparse
import codecs
import copy
import hashlib
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS = ("labram", "cbramod")
AMP_DEFAULT = False         # bf16 (decision of 29 Nov) was to become the default only if PC5/01's check passed;
                            # it did not at batch 64 (no speed-up): see PC5/foundation_model/REPORT.md. amp=True works.
SFREQ = 128                 # package sampling rate
TARGET_SFREQ = 200          # both models
PATCH = 200                 # 1-s patches
UNIT_UV = 100.0             # model input unit: 100 uV
EMBED_DIM = 200             # both base models

# Same lists as preprocess.CH19 / CH10 (a test checks they stay equal).
CH19 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4", "T6", "O1", "O2"]
CH10 = ["F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]

WEIGHTS = {
    "labram": {
        "file": "labram-base.pth",
        "sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
        "bytes": 96612769,
        "url": "https://github.com/935963004/LaBraM/raw/main/checkpoints/labram-base.pth",
    },
    "cbramod": {
        "file": "cbramod_pretrained_weights.pth",
        "sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
        "bytes": 19775842,
        "url": "https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth",
    },
}

# LaBraM's electrode vocabulary (utils.standard_1020 in the authors' code): index + 1 selects the position embedding.
STANDARD_1020 = [
    "FP1", "FPZ", "FP2",
    "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "CB1", "CB2",
    "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
    "CFC1", "CFC2", "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8",
    "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8",
    "T1", "T2", "FTT9h", "TTP7h", "TPP9h", "FTT10h", "TPP8h", "TPP10h",
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
]
LABRAM_MAX_PATCHES = 16     # time_embed has 16 rows: at most 16 s

# CBraMod's pretraining channel order (preprocessing_tueg_for_pretraining.py: FP1, FP2, F3, F4, C3, C4, P3, P4, O1,
# O2, F7, F8, T3, T4, T5, T6, FZ, CZ, PZ). A 10-channel input keeps the same relative order.
CBRAMOD_ORDER = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                 "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]


# --------------------------------------------------------------------------------------------- weights
def weights_dir() -> Path:
    d = os.environ.get("NS_FM_WEIGHTS")
    if d:
        return Path(d)
    ws = os.environ.get("NS_WORKSPACE")
    if not ws:
        raise RuntimeError("Set NS_WORKSPACE (or NS_FM_WEIGHTS) so the foundation-model weights can be found.")
    return Path(ws) / "epilepsy" / "foundation_weights"


def weights_path(name: str) -> Path:
    return weights_dir() / WEIGHTS[name]["file"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_load(path):
    """torch.load(weights_only=True), allowing only the plain data types the official files contain
    (LaBraM's file also stores its training arguments: an argparse.Namespace with numpy scalars)."""
    allowed = [argparse.Namespace, np.dtype, (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
               (codecs.encode, "_codecs.encode")]
    allowed += [getattr(np.dtypes, n) for n in ("Float64DType", "Float32DType", "Int64DType", "Int32DType",
                                                "BoolDType") if hasattr(np.dtypes, n)]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def _read_weights(name, path=None, verify=True):
    path = Path(path) if path is not None else weights_path(name)
    if not path.is_file():
        w = WEIGHTS[name]
        raise FileNotFoundError(f"{name}: weights not found at {path}. Download {w['url']} to that path "
                                f"(SHA-256 {w['sha256']}), or pass pretrained=False.")
    digest = sha256_file(path)
    if verify and digest != WEIGHTS[name]["sha256"]:
        raise ValueError(f"{name}: SHA-256 of {path} is {digest}, expected {WEIGHTS[name]['sha256']}.")
    return _safe_load(path), {"file": path.name, "sha256": digest}


# --------------------------------------------------------------------------------------------- resampling
def resample_matrix(n_in: int, sfreq_in: int = SFREQ, sfreq_out: int = TARGET_SFREQ) -> torch.Tensor:
    """[n_in, n_out] float32 matrix M with x @ M == scipy.signal.resample_poly(x, up, down, axis=-1)."""
    from scipy.signal import resample_poly
    r = Fraction(sfreq_out, sfreq_in)
    if (n_in * r.numerator) % r.denominator:
        raise ValueError(f"{n_in} samples at {sfreq_in} Hz do not give a whole number of samples at {sfreq_out} Hz.")
    m = resample_poly(np.eye(n_in), r.numerator, r.denominator, axis=0)      # [n_out, n_in], column j = impulse j
    return torch.tensor(np.ascontiguousarray(m.T), dtype=torch.float32)


# --------------------------------------------------------------------------------------------- LaBraM encoder
def _drop_path(x, p: float, training: bool):
    if p == 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask / keep


class _DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return _drop_path(x, self.p, self.training)


class _LabramTemporalConv(nn.Module):
    """[B, N, A, 200] -> [B, N*A, 200]: three 1-D convolutions over each 1-s patch (8 maps x 25 steps)."""

    def __init__(self, out_chans=8):
        super().__init__()
        self.conv1 = nn.Conv2d(1, out_chans, kernel_size=(1, 15), stride=(1, 8), padding=(0, 7))
        self.gelu1 = nn.GELU()
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.gelu2 = nn.GELU()
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)
        self.gelu3 = nn.GELU()

    def forward(self, x):
        b, n, a, t = x.shape
        x = x.reshape(b, 1, n * a, t)
        x = self.gelu1(self.norm1(self.conv1(x)))
        x = self.gelu2(self.norm2(self.conv2(x)))
        x = self.gelu3(self.norm3(self.conv3(x)))              # [B, C, N*A, T']
        return x.permute(0, 2, 3, 1).reshape(b, n * a, -1)     # 'B C NA T -> B NA (T C)'


class _LabramAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)          # fine-tuning recipe: --disable_qkv_bias
        self.q_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q).type_as(v)
        k = self.k_norm(k).type_as(v)
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, -1)
        return self.proj(x)


class _LabramMlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _LabramBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, drop_path, init_values):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _LabramAttention(dim, num_heads)
        self.drop_path = _DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _LabramMlp(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))


class LabramEncoder(nn.Module):
    """LaBraM-Base fine-tuning encoder (labram_base_patch200_200 with --abs_pos_emb --disable_rel_pos_bias
    --disable_qkv_bias, layer scale 0.1, mean pooling): [B, N, A, 200] + electrode indices -> [B, 200]."""

    def __init__(self, embed_dim=EMBED_DIM, depth=12, num_heads=10, mlp_ratio=4.0, drop_path=0.1, init_values=0.1):
        super().__init__()
        self.patch_embed = _LabramTemporalConv(out_chans=8)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 128 + 1, embed_dim))
        self.time_embed = nn.Parameter(torch.zeros(1, LABRAM_MAX_PATCHES, embed_dim))
        dpr = [v.item() for v in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([_LabramBlock(embed_dim, num_heads, mlp_ratio, dpr[i], init_values)
                                     for i in range(depth)])
        self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6)       # mean pooling: `norm` is Identity, fc_norm is new
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
        for i, blk in enumerate(self.blocks):                   # fix_init_weight
            blk.attn.proj.weight.data.div_((2.0 * (i + 1)) ** 0.5)
            blk.mlp.fc2.weight.data.div_((2.0 * (i + 1)) ** 0.5)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, input_chans):
        b, n, a, _ = x.shape
        x = self.patch_embed(x)                                                     # [B, N*A, D]
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        pe = self.pos_embed[:, input_chans]                                         # [1, N+1, D]
        pos = pe[:, 1:, :].unsqueeze(2).expand(b, -1, a, -1).flatten(1, 2)          # token n*A + a
        x = x + torch.cat((pe[:, :1, :].expand(b, -1, -1), pos), dim=1)
        te = self.time_embed[:, :a, :].unsqueeze(1).expand(b, n, -1, -1).flatten(1, 2)
        x = torch.cat((x[:, :1], x[:, 1:] + te), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.fc_norm(x[:, 1:].mean(1))


# --------------------------------------------------------------------------------------------- CBraMod encoder
class _CBraModPatchEmbedding(nn.Module):
    def __init__(self, in_dim=200, d_model=200, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(19, 7), stride=(1, 1), padding=(9, 3), groups=d_model))
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)  # pretraining only; kept to load
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU())
        self.spectral_proj = nn.Sequential(nn.Linear(in_dim // 2 + 1, d_model), nn.Dropout(dropout))

    def forward(self, x):
        b, c, s, p = x.shape
        x2 = x.reshape(b, 1, c * s, p)
        emb = self.proj_in(x2).permute(0, 2, 1, 3).reshape(b, c, s, self.d_model)
        spec = torch.fft.rfft(x2.reshape(b * c * s, p).float(), dim=-1, norm="forward").abs()
        emb = emb + self.spectral_proj(spec.reshape(b, c, s, p // 2 + 1))
        pos = self.positional_encoding(emb.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return emb + pos


class _CrissCrossLayer(nn.Module):
    """Pre-norm layer: half the features attend across channels (per patch), half across patches (per channel)."""

    def __init__(self, d_model=200, nhead=8, dim_feedforward=800, dropout=0.1):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _sa_block(self, x):
        b, c, s, d = x.shape
        h = d // 2
        xs = x[..., :h].transpose(1, 2).reshape(b * s, c, h)
        xt = x[..., h:].reshape(b * c, s, h)
        xs = self.self_attn_s(xs, xs, xs, need_weights=False)[0].reshape(b, s, c, h).transpose(1, 2)
        xt = self.self_attn_t(xt, xt, xt, need_weights=False)[0].reshape(b, c, s, h)
        return self.dropout1(torch.cat((xs, xt), dim=3))

    def forward(self, x):
        x = x + self._sa_block(self.norm1(x))
        return x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x))))))


class _CBraModStack(nn.Module):
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CBraModEncoder(nn.Module):
    """CBraMod backbone (in_dim = out_dim = d_model = 200, feed-forward 800, 12 layers, 8 heads):
    [B, C, S, 200] -> [B, 200] by averaging the patch representations (the authors' 'avgpooling_patch_reps')."""

    def __init__(self, d_model=EMBED_DIM, dim_feedforward=800, n_layer=12, nhead=8, dropout=0.1):
        super().__init__()
        self.patch_embedding = _CBraModPatchEmbedding(200, d_model, dropout)
        self.encoder = _CBraModStack(_CrissCrossLayer(d_model, nhead, dim_feedforward, dropout), n_layer)
        self.proj_out = nn.Sequential(nn.Linear(d_model, 200))  # reconstruction head: loaded, then dropped
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.proj_out(self.encoder(self.patch_embedding(x))).mean(dim=(1, 2))


# --------------------------------------------------------------------------------------------- wrapper
class FoundationModel(nn.Module):
    inputs = ("x",)

    def __init__(self, name, encoder, n_chans, n_times, n_classes, ch_names, chan_index, in_uv, sfreq, amp,
                 head_dropout):
        super().__init__()
        self.name = name
        self.encoder = encoder
        self.n_chans, self.n_times, self.n_classes = n_chans, n_times, n_classes
        self.ch_names = list(ch_names)
        self.in_uv = float(in_uv)
        self.sfreq = sfreq
        self.amp = bool(amp)
        self.embed_dim = EMBED_DIM
        self.register_buffer("_resample", resample_matrix(n_times, sfreq, TARGET_SFREQ), persistent=False)
        self.register_buffer("_chan_index", torch.as_tensor(chan_index, dtype=torch.long), persistent=False)
        self.n_patches = self._resample.shape[1] // PATCH
        if self._resample.shape[1] % PATCH:
            raise ValueError(f"n_times={n_times} at {sfreq} Hz is not a whole number of seconds.")
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.head = nn.Linear(EMBED_DIM, n_classes)
        self.pretrained_info = None
        self.config = {}

    @property
    def precision(self) -> str:
        return "bf16-mixed" if self.amp else "fp32"

    def patches(self, x):
        """float32 [B, C, n_times] (input units) -> float32 [B, C', n_patches, 200] in 100 uV, model channel order."""
        if x.ndim != 3 or x.shape[1] != self.n_chans or x.shape[2] != self.n_times:
            raise ValueError(f"{self.name}: expected [batch, {self.n_chans}, {self.n_times}], got {tuple(x.shape)}")
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float() * (self.in_uv / UNIT_UV)
            if self.name == "cbramod":
                x = x.index_select(1, self._chan_index)
            x = x @ self._resample
            return x.reshape(x.shape[0], x.shape[1], self.n_patches, PATCH)

    def _encode(self, p):
        if self.name == "labram":
            return self.encoder(p, self._chan_index)
        return self.encoder(p)

    def embed(self, x):
        p = self.patches(x)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp and p.is_cuda):
            z = self._encode(p)
        return z.float()

    def forward(self, x):
        return self.head(self.head_drop(self.embed(x)))


def _load_labram(encoder, path=None, verify=True):
    ck, info = _read_weights("labram", path, verify)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    sd = {k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")}   # authors' model_filter_name
    res = encoder.load_state_dict(sd, strict=False)
    missing, unexpected = set(res.missing_keys), set(res.unexpected_keys)
    if missing != {"fc_norm.weight", "fc_norm.bias"} or not unexpected <= {"lm_head.weight", "lm_head.bias",
                                                                           "mask_token", "norm.weight", "norm.bias"}:
        raise RuntimeError(f"labram: unexpected key mismatch: missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    info.update(n_loaded=len(sd) - len(unexpected), missing=sorted(missing), unused=sorted(unexpected))
    return info


def _load_cbramod(encoder, path=None, verify=True):
    sd, info = _read_weights("cbramod", path, verify)
    encoder.load_state_dict(sd, strict=True)
    info.update(n_loaded=len(sd), missing=[], unused=["proj_out (reconstruction head, replaced by Identity)"])
    return info


def build_model(name: str, n_chans: int = 19, n_times: int = 512, n_classes: int = 2, *, ch_names=None,
                pretrained: bool = True, weights_file=None, verify_sha256: bool = True, in_uv: float = 1.0,
                sfreq: int = SFREQ, amp=None, drop_path: float = 0.1, dropout: float = 0.1,
                head_dropout: float = 0.0) -> FoundationModel:
    """LaBraM-Base or CBraMod with a new linear head. `amp=None` takes AMP_DEFAULT. `pretrained=False` keeps the
    authors' random initialisation (tests, or a from-scratch control). `drop_path` is LaBraM's stochastic depth
    (authors' fine-tuning 0.1); `dropout` is CBraMod's internal dropout (authors' 0.1)."""
    name = name.lower()
    if name not in MODELS:
        raise ValueError(f"unknown foundation model {name!r}; choose from {MODELS}")
    if ch_names is None:
        ch_names = {19: CH19, 10: CH10}.get(n_chans)
        if ch_names is None:
            raise ValueError(f"give ch_names for n_chans={n_chans}")
    ch_names = [c.upper() for c in ch_names]
    if len(ch_names) != n_chans or len(set(ch_names)) != n_chans:
        raise ValueError("ch_names must list n_chans different channels")
    n_out = n_times * TARGET_SFREQ / sfreq
    if n_out != int(n_out) or int(n_out) % PATCH:
        raise ValueError(f"n_times={n_times} at {sfreq} Hz is not a whole number of seconds")
    if name == "labram":
        if int(n_out) // PATCH > LABRAM_MAX_PATCHES:
            raise ValueError(f"LaBraM takes at most {LABRAM_MAX_PATCHES} s per window")
        unknown = [c for c in ch_names if c not in STANDARD_1020]
        if unknown:
            raise ValueError(f"labram: channels not in its electrode list: {unknown}")
        chan_index = [0] + [STANDARD_1020.index(c) + 1 for c in ch_names]
        encoder = LabramEncoder(drop_path=drop_path)
    else:
        unknown = [c for c in ch_names if c not in CBRAMOD_ORDER]
        if unknown:
            raise ValueError(f"cbramod: channels outside its 19 pretraining channels: {unknown}")
        chan_index = [ch_names.index(c) for c in CBRAMOD_ORDER if c in ch_names]
        encoder = CBraModEncoder(dropout=dropout)
    info = None
    if pretrained:
        info = (_load_labram if name == "labram" else _load_cbramod)(encoder, weights_file, verify_sha256)
    if name == "cbramod":
        encoder.proj_out = nn.Identity()                   # as the authors do before fine-tuning
    model = FoundationModel(name, encoder, n_chans, n_times, n_classes, ch_names, chan_index, in_uv, sfreq,
                            AMP_DEFAULT if amp is None else amp, head_dropout)
    if name == "labram":                                   # authors' head init: trunc_normal(0.02) x init_scale 0.001
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        model.head.weight.data.mul_(0.001)
        nn.init.zeros_(model.head.bias)
    model.pretrained_info = info
    model.config = {"model": name, "pretrained": bool(pretrained), "weights": info, "n_chans": n_chans,
                    "ch_names": ch_names, "n_times": n_times, "sfreq_in": sfreq, "sfreq_model": TARGET_SFREQ,
                    "resample": "scipy.signal.resample_poly 25/16 (matrix)", "unit_uv": UNIT_UV, "in_uv": in_uv,
                    "precision": model.precision, "drop_path": drop_path if name == "labram" else None,
                    "dropout": dropout if name == "cbramod" else None, "head_dropout": head_dropout,
                    "pooling_inside_window": "mean of patch tokens"}
    return model


# --------------------------------------------------------------------------------------------- LaBraM-MS (Study 2)
# Added by PC4 (ops prompt PC4/07, one-off ownership exception, 6 Dec); the wrapper above is unchanged.
MS_N_FEATURES = 24          # coverage, mean duration, occurrence of maps 1-4; 12 transition probabilities
MS_HIDDEN = 32


class LabramMS(nn.Module):
    """Study 2 model `labram_ms` (draft preregistration, *Model: LaBraM-MS*): LaBraM with a microstate branch joined
    per window, before patient pooling.

      EEG branch:        PC5's LaBraM wrapper (`build_model("labram")`), its window embedding (200 values), i.e. what
                         LaBraM passes to its output layer in Study 1. Its own head is not used (Identity).
      microstate branch: the window's x_ms is backfitted to the 4 study-template maps (`set_maps`; jobs load them
                         with the pinned SHA-256): every sample gets the map with the highest |r|, polarity ignored,
                         no smoothing (PC4's level0.microstate_lr.window_labels); the 24 window features of
                         level0.microstate_lr.features_runs; then LayerNorm(24), Linear(24 -> 32), GELU.
      join:              concatenation per window -> embedding of 232 values; `head` (window mode) or PC2's gated
                         attention pool (attention mode) gives the patient probability, as for every model.

    The features are not differentiable (labels are an argmax) and are computed on the CPU in float64.
    Fine-tuning: `new_modules()` (the microstate branch) is trained with the new output layer in the head-only
    epochs, then with the whole network (train.py). The pre arm loads the LaBraM stage 1 checkpoint into
    `stage1_module` (the backbone); the head and the microstate branch start fresh."""

    inputs = ("x", "x_ms")

    def __init__(self, fm: FoundationModel, n_classes: int = 2):
        super().__init__()
        if fm.name != "labram":
            raise ValueError("labram_ms is built on the labram wrapper")
        self.name = "labram_ms"
        self.fm = fm
        self.fm.head = nn.Identity()                     # the window head of labram_ms is `self.head`
        self.ms = nn.Sequential(nn.LayerNorm(MS_N_FEATURES), nn.Linear(MS_N_FEATURES, MS_HIDDEN), nn.GELU())
        self.embed_dim = fm.embed_dim + MS_HIDDEN
        self.head = nn.Linear(self.embed_dim, n_classes)
        self.n_chans, self.n_times, self.n_classes = fm.n_chans, fm.n_times, n_classes
        self.register_buffer("maps", torch.zeros(4, fm.n_chans))
        self.maps_set = False

    # maps: the study template, [4, n_chans]; saved with the model, never trained
    def set_maps(self, maps):
        maps = torch.as_tensor(np.asarray(maps, dtype=np.float32))
        if maps.shape != self.maps.shape:
            raise ValueError(f"maps must be {tuple(self.maps.shape)}, got {tuple(maps.shape)}")
        self.maps.copy_(maps.to(self.maps.device))
        self.maps_set = True
        return self

    @property
    def stage1_module(self):
        return self.fm

    @property
    def pretrained_info(self):
        return self.fm.pretrained_info

    @property
    def amp(self):
        return self.fm.amp

    @property
    def precision(self) -> str:
        return self.fm.precision

    @property
    def config(self) -> dict:
        return dict(self.fm.config, model="labram_ms", embed_dim=self.embed_dim, microstate_branch={
            "features": MS_N_FEATURES, "hidden": MS_HIDDEN, "layers": "LayerNorm, Linear, GELU",
            "backfit": "every sample of x_ms, argmax |r| with the 4 study-template maps, polarity ignored, no smoothing",
            "feature_function": "level0.microstate_lr.window_labels + features_runs (one run per window)"})

    def new_modules(self):
        """Modules that are new at fine-tuning besides the head (trained in the head-only epochs too)."""
        return [self.ms]

    def ms_features(self, x_ms):
        """x_ms [B, C, T] -> [B, 24] float32 on x_ms's device (PC4's Level 0 functions, one window = one run)."""
        if not self.maps_set:
            raise RuntimeError("call set_maps(maps) with the study template first")
        from experiments.epilepsy.level0 import microstate_lr as MSL
        a = x_ms.detach().float().cpu().numpy().astype(np.float64)
        maps = self.maps.detach().cpu().numpy().astype(np.float64)
        f = np.stack([MSL.features_runs([lab]) for lab in MSL.window_labels(a, maps)]) if len(a) else \
            np.zeros((0, MS_N_FEATURES))
        return torch.as_tensor(f, dtype=torch.float32, device=x_ms.device)

    def embed(self, x, x_ms):
        z = self.fm.embed(x)                                        # [B, 200] float32
        h = self.ms(self.ms_features(x_ms).to(z.dtype))             # [B, 32]
        return torch.cat([z, h], dim=1)

    def forward(self, x, x_ms):
        return self.head(self.embed(x, x_ms))


def build_labram_ms(n_chans: int = 19, n_times: int = 512, n_classes: int = 2, **kw) -> LabramMS:
    """`labram_ms`: the labram wrapper built exactly as `build_model("labram", ..., **kw)` (published weights when
    pretrained=True), plus the microstate branch and a new head (LaBraM's head init)."""
    model = LabramMS(build_model("labram", n_chans, n_times, n_classes, **kw), n_classes)
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    model.head.weight.data.mul_(0.001)
    nn.init.zeros_(model.head.bias)
    return model


def n_parameters(model, trainable_only=True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def _main():
    ap = argparse.ArgumentParser(description="Where the foundation-model weights go, and whether they check out.")
    ap.add_argument("--where", action="store_true", help="print the folder, URLs and SHA-256, and check the files")
    args = ap.parse_args()
    if args.where:
        print("folder:", weights_dir())
        for name, w in WEIGHTS.items():
            p = weights_path(name)
            state = ("OK" if sha256_file(p) == w["sha256"] else "SHA-256 MISMATCH") if p.is_file() else "missing"
            print(f"{name}: {p.name} [{state}]\n  url    {w['url']}\n  sha256 {w['sha256']}  ({w['bytes']:,} bytes)")


if __name__ == "__main__":
    _main()
