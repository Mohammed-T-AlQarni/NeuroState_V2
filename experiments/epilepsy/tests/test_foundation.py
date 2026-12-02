"""Tests for models/foundation.py (PC5): LaBraM and CBraMod wrappers. Fake data only.

PC2's train.fit / predict_patients are not on the shared branch yet, so the fine-tuning test uses a minimal loop
of its own (`mini_fit`, here in tests/ only). The integration test through fit / predict_patients follows later.
Tests that need the pretrained weight files skip when the files are not in NS_FM_WEIGHTS / NS_WORKSPACE.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from experiments.epilepsy import fake_data
from experiments.epilepsy.models import foundation as fm
from experiments.epilepsy.preprocess import CH10, CH19

CUDA = torch.cuda.is_available()
DEV = "cuda" if CUDA else "cpu"


def _have_weights(name):
    try:
        return fm.weights_path(name).is_file()
    except RuntimeError:
        return False


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    out = tmp_path_factory.mktemp("fm_fake") / "pkg"
    fake_data.write_package(out, seed=0)
    return out


def _uv(shape, seed=0, scale=20.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * scale


# ----------------------------------------------------------------------------------------- constants and mapping
def test_channel_lists_match_package():
    assert fm.CH19 == CH19 and fm.CH10 == CH10


def test_labram_channel_indices():
    m = fm.build_model("labram", pretrained=False)
    idx = m._chan_index.tolist()
    assert idx[0] == 0 and len(idx) == 20
    assert [fm.STANDARD_1020[i - 1] for i in idx[1:]] == CH19            # T3/T4/T5/T6 keep their TUH names


def test_cbramod_channel_order():
    m = fm.build_model("cbramod", pretrained=False)
    assert [CH19[i] for i in m._chan_index.tolist()] == fm.CBRAMOD_ORDER
    m10 = fm.build_model("cbramod", n_chans=10, pretrained=False)
    assert [CH10[i] for i in m10._chan_index.tolist()] == [c for c in fm.CBRAMOD_ORDER if c in CH10]


def test_resample_matrix_equals_scipy():
    from scipy.signal import resample_poly
    x = np.random.default_rng(0).standard_normal((3, 512))
    m = fm.resample_matrix(512).numpy().astype(np.float64)
    assert m.shape == (512, 800)
    np.testing.assert_allclose(x @ m, resample_poly(x, 25, 16, axis=-1), atol=1e-5)


def test_resample_keeps_a_10hz_rhythm():
    t = np.arange(512) / 128.0
    y = np.sin(2 * np.pi * 10 * t) @ fm.resample_matrix(512).numpy()
    ref = np.sin(2 * np.pi * 10 * np.arange(800) / 200.0)
    assert np.max(np.abs(y[50:-50] - ref[50:-50])) < 0.02                 # edges aside (zero padding)


# ----------------------------------------------------------------------------------------- shapes and interface
@pytest.mark.parametrize("name", fm.MODELS)
@pytest.mark.parametrize("n_chans", [19, 10])
def test_forward_shapes_and_head_split(name, n_chans):
    torch.manual_seed(0)
    m = fm.build_model(name, n_chans=n_chans, pretrained=False, amp=False).eval()
    x = _uv((3, n_chans, 512))
    with torch.no_grad():
        logits, z = m(x), m.embed(x)
    assert logits.shape == (3, 2) and logits.dtype == torch.float32
    assert z.shape == (3, m.embed_dim) and m.embed_dim == 200
    torch.testing.assert_close(m.head(z), logits)
    assert isinstance(m.head, torch.nn.Linear) and m.inputs == ("x",)
    assert m.precision == "fp32" and m.config["n_chans"] == n_chans


@pytest.mark.parametrize("name", fm.MODELS)
def test_patches_layout_and_unit(name):
    m = fm.build_model(name, pretrained=False)
    x = _uv((2, 19, 512), scale=100.0)
    p = m.patches(x)
    assert p.shape == (2, 19, 4, 200) and p.dtype == torch.float32
    first = 0 if name == "labram" else m._chan_index[0].item()             # FP1 is first in both orders
    ref = (x[:, first] / 100.0) @ fm.resample_matrix(512)
    torch.testing.assert_close(p[:, 0].reshape(2, 800), ref)


@pytest.mark.parametrize("name", fm.MODELS)
def test_in_uv_scaling(name):
    torch.manual_seed(0)
    a = fm.build_model(name, pretrained=False, amp=False).eval()
    b = fm.build_model(name, pretrained=False, amp=False, in_uv=50.0).eval()
    b.load_state_dict(a.state_dict())
    x = _uv((2, 19, 512))
    with torch.no_grad():
        torch.testing.assert_close(a(x), b(x / 50.0), rtol=1e-4, atol=1e-5)


def test_bad_arguments():
    with pytest.raises(ValueError):
        fm.build_model("biot")
    with pytest.raises(ValueError):
        fm.build_model("labram", n_times=500, pretrained=False)            # not whole seconds
    with pytest.raises(ValueError):
        fm.build_model("labram", n_times=128 * 17, pretrained=False)       # more than 16 s
    with pytest.raises(ValueError):
        fm.build_model("cbramod", n_chans=2, ch_names=["FP1", "A1"], pretrained=False)
    with pytest.raises(ValueError):
        fm.build_model("labram", pretrained=False)(torch.zeros(1, 10, 512))


def test_missing_weights_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download"):
        fm.build_model("cbramod", weights_file=tmp_path / "none.pth")


# ----------------------------------------------------------------------------------------- pretrained weights
@pytest.mark.parametrize("name", fm.MODELS)
def test_pretrained_weights_load(name):
    if not _have_weights(name):
        pytest.skip("weights not downloaded on this PC")
    m = fm.build_model(name)
    info = m.pretrained_info
    assert info["sha256"] == fm.WEIGHTS[name]["sha256"]
    if name == "labram":
        assert info["missing"] == ["fc_norm.bias", "fc_norm.weight"]
        assert set(info["unused"]) <= {"lm_head.weight", "lm_head.bias", "mask_token", "norm.weight", "norm.bias"}
    else:
        assert isinstance(m.encoder.proj_out, torch.nn.Identity)
    ref = fm.build_model(name, pretrained=False)
    differs = [k for k, v in m.encoder.state_dict().items()
               if not torch.equal(v, ref.encoder.state_dict()[k])]
    assert len(differs) > 100                                              # the weights really were replaced


def test_wrong_checksum_is_refused(tmp_path):
    if not _have_weights("cbramod"):
        pytest.skip("weights not downloaded on this PC")
    bad = tmp_path / "w.pth"
    bad.write_bytes(fm.weights_path("cbramod").read_bytes() + b"\0")
    with pytest.raises(ValueError, match="SHA-256"):
        fm.build_model("cbramod", weights_file=bad)


# ----------------------------------------------------------------------------------------- minimal fine-tuning
def _load_patients(pkg, groups, band="x", folder="windows19"):
    lab = pd.read_csv(pkg / "labels.csv")
    out = []
    for g in groups:
        for f in sorted((pkg / folder / g).glob("*.npz")):
            with np.load(f) as z:
                x = z[band].astype(np.float32)
            row = lab[lab.pid == f.stem]
            y = int(row.label.iloc[0] == "epilepsy") if len(row) else int(f.stem[-1]) % 2
            out.append((f.stem, x, y))
    return out


def mini_fit(model, patients, epochs=1, draws=16, batch=16, lr=1e-4, seed=0, device=DEV):
    """Minimal balanced loop (tests only): `draws` random windows per patient per epoch, Adam, cross-entropy."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    losses = []
    for _ in range(epochs):
        xs, ys = [], []
        for _, x, y in patients:
            idx = rng.integers(0, len(x), draws)
            xs.append(x[idx])
            ys += [y] * draws
        xs, ys = np.concatenate(xs), np.asarray(ys)
        order = rng.permutation(len(ys))
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            xb = torch.from_numpy(xs[j]).to(device)
            yb = torch.from_numpy(ys[j]).long().to(device)
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return losses


@torch.no_grad()
def predict(model, patients, device=DEV, batch=64):
    model.to(device).eval()
    out = {}
    for pid, x, _ in patients:
        p = [torch.softmax(model(torch.from_numpy(x[i:i + batch]).to(device)), 1)[:, 1]
             for i in range(0, len(x), batch)]
        out[pid] = torch.cat(p).mean().item()
    return out


@pytest.mark.parametrize("name", fm.MODELS)
def test_one_finetuning_epoch_on_fake_package(pkg, name):
    pats = _load_patients(pkg, ["tuep_epi", "tuep_ctrl"])[:8] + _load_patients(pkg, ["tuep_ctrl"])[:4]
    m = fm.build_model(name, pretrained=_have_weights(name), amp=CUDA)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    losses = mini_fit(m, pats, epochs=1, draws=4, batch=8)
    assert losses and all(np.isfinite(losses))
    changed = [k for k, v in m.state_dict().items() if not torch.equal(v.cpu(), before[k].cpu())]
    assert any(k.startswith("head") for k in changed) and any(k.startswith("encoder") for k in changed)
    probs = predict(m, pats)
    assert len(probs) == len(pats) and all(0.0 <= p <= 1.0 for p in probs.values())


@pytest.mark.parametrize("name", fm.MODELS)
def test_ten_channel_version_runs(pkg, name):
    pats = []
    for g in ("nigeria", "guinea_bissau"):
        pats += _load_patients(pkg, [g], folder="windows10")[:2]
    assert pats and pats[0][1].shape[1:] == (10, 512)
    m = fm.build_model(name, n_chans=10, pretrained=_have_weights(name), amp=CUDA)
    losses = mini_fit(m, pats, epochs=1, draws=4, batch=8)
    assert all(np.isfinite(losses))
    assert len(predict(m, pats)) == len(pats)


@pytest.mark.skipif(not CUDA, reason="bf16 autocast check needs CUDA")
@pytest.mark.parametrize("name", fm.MODELS)
def test_bf16_close_to_fp32_and_float32_out(name):
    torch.manual_seed(0)
    m32 = fm.build_model(name, pretrained=_have_weights(name), amp=False).to("cuda").eval()
    m16 = fm.build_model(name, pretrained=False, amp=True).to("cuda").eval()
    m16.load_state_dict(m32.state_dict())
    x = _uv((8, 19, 512)).to("cuda")
    with torch.no_grad():
        z32, z16 = m32.embed(x), m16.embed(x)
    assert z16.dtype == torch.float32 and m16.precision == "bf16-mixed"
    cos = torch.nn.functional.cosine_similarity(z32, z16, dim=1)
    assert cos.min().item() > 0.98


@pytest.mark.skipif(not CUDA, reason="determinism check runs on CUDA")
@pytest.mark.parametrize("name", fm.MODELS)
def test_same_seed_same_predictions(pkg, name):
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    pats = _load_patients(pkg, ["tuep_epi"])[:3] + _load_patients(pkg, ["tuep_ctrl"])[:3]
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        m = fm.build_model(name, pretrained=_have_weights(name), amp=True)
        mini_fit(m, pats, epochs=1, draws=4, batch=8, seed=0)
        runs.append(predict(m, pats))
    assert runs[0] == runs[1]
