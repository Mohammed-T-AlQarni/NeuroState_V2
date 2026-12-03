"""PC2 models: forward shapes, embeddings, parameter counts, maps, pooling, sampler. Synthetic tensors only."""
import numpy as np
import pytest
import torch

from experiments import microstates as msx
from experiments.epilepsy import sampler
from experiments.epilepsy.models import NAMES, AttentionPool, build_model, n_params, pool
from experiments.epilepsy.models.hybrid import corr_traces

# parameter counts at 19 x 512, 2 classes (recorded in PC2 checkpoint 01; a change here means the network changed)
EXPECTED_PARAMS = {"eegnet": 1922, "hybrid": 8370, "seqcnn": 6450}

MAPS = np.random.default_rng(0).standard_normal((4, 19))


def _model(name, n_chans=19):
    m = build_model(name, n_chans=n_chans, n_times=512, n_classes=2)
    if hasattr(m, "set_maps"):
        m.set_maps(MAPS[:, :n_chans])
    return m.eval()


def _call(m, x):
    return m(x, x) if len(m.inputs) == 2 else m(x)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n_chans", [19, 10])
def test_forward_shapes(name, n_chans):
    m = _model(name, n_chans)
    x = torch.randn(5, n_chans, 512) * 20
    with torch.no_grad():
        out = _call(m, x)
        z = m.embed(x, x) if len(m.inputs) == 2 else m.embed(x)
    assert out.shape == (5, 2)
    assert z.shape == (5, m.embed_dim)
    assert torch.allclose(m.head(z), out, atol=1e-5)
    assert isinstance(m.head, torch.nn.Linear) and m.head.in_features == m.embed_dim


@pytest.mark.parametrize("name", sorted(EXPECTED_PARAMS))
def test_param_counts(name):
    assert n_params(_model(name)) == EXPECTED_PARAMS[name]


def test_braindecode_param_counts_positive():
    for name in ("deep4", "shallow"):
        assert n_params(_model(name)) > 10_000


def test_unknown_and_non_network_names():
    for bad in ("late_fusion", "nonsense"):   # labram / cbramod are routed to PC5's wrappers (test_train_foundation)
        with pytest.raises(ValueError):
            build_model(bad)


@pytest.mark.parametrize("name", ["hybrid", "seqcnn"])
def test_maps_required_and_checked(name):
    m = build_model(name)
    x = torch.randn(2, 19, 512)
    with pytest.raises(RuntimeError):
        _call(m, x)
    with pytest.raises(ValueError):
        m.set_maps(np.zeros((4, 10)))


def test_corr_traces_match_microstates():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 19, 512)).astype(np.float32)
    got = corr_traces(torch.from_numpy(x), torch.from_numpy(MAPS.astype(np.float32))).numpy()
    for i in range(3):
        np.testing.assert_allclose(got[i], msx.corr_sequence(x[i], MAPS), atol=1e-5)


def test_mean_pool():
    logits = torch.tensor([[0.0, 0.0], [0.0, 100.0]])
    assert float(pool(logits, "mean")) == pytest.approx(0.75)


def test_attention_pool_mask_and_weights():
    torch.manual_seed(0)
    attn = AttentionPool(8, hidden=4)
    h = torch.randn(2, 5, 8)
    mask = torch.tensor([[True] * 5, [True, True, False, False, False]])
    w = attn.weights(h, mask)
    assert torch.allclose(w.sum(1), torch.ones(2))
    assert (w[1, 2:] == 0).all()
    # a padded bag scores the same as the unpadded one
    p_masked = pool(h, "attention", attn, mask)[1]
    p_short = pool(h[1, :2], "attention", attn)
    assert torch.allclose(p_masked, p_short, atol=1e-6)


def test_window_sampler_equal_per_patient_and_balanced():
    rng = np.random.default_rng(0)
    labels = np.array([1] * 6 + [0] * 3)
    n_win = np.array([10, 200, 210, 50, 210, 3, 210, 100, 7])
    plan = sampler.window_epoch(list(range(9)), labels, n_win, rng, windows_per_patient=64, batch=64)
    flat = np.concatenate(plan)
    counts = np.bincount(flat[:, 0], minlength=9)
    # same total per class; within a class at most 1 apart; window count doesn't matter
    assert counts[labels == 1].sum() == counts[labels == 0].sum() == 64 * 9 // 2
    assert np.ptp(counts[labels == 1]) <= 1 and np.ptp(counts[labels == 0]) <= 1
    for b in plan:
        y = labels[b[:, 0]]
        assert y.sum() * 2 == len(b)
    # indices are valid, and without replacement while a patient has enough windows
    assert (flat[:, 1] < n_win[flat[:, 0]]).all()
    p = 2  # 210 windows, 48 draws
    assert len(set(flat[flat[:, 0] == p, 1])) == counts[p]


def test_window_sampler_run_a_gives_64_each():
    plan = sampler.window_epoch(list(range(8)), [1, 0] * 4, [210] * 8, np.random.default_rng(3))
    assert (np.bincount(np.concatenate(plan)[:, 0]) == 64).all()


def test_bag_sampler_balanced_and_capped():
    rng = np.random.default_rng(0)
    labels = np.array([1] * 10 + [0] * 3)
    n_win = np.array([5, 100, 210] * 4 + [20])
    plan = sampler.bag_epoch(list(range(13)), labels, n_win, rng, bag_patients=4, bag_k=32)
    assert len(plan) == 5
    seen = []
    for step in plan:
        ps = [p for p, _ in step]
        assert labels[ps].sum() == 2 and len(ps) == 4
        for p, idx in step:
            assert len(idx) == min(32, n_win[p]) and len(set(idx)) == len(idx)
            seen.append(p)
    assert set(np.flatnonzero(labels == 1)) <= set(seen)  # every patient of the larger class once


def test_sampler_same_seed_same_plan():
    a = sampler.window_epoch(list(range(6)), [1, 1, 1, 0, 0, 0], [50] * 6, np.random.default_rng(7))
    b = sampler.window_epoch(list(range(6)), [1, 1, 1, 0, 0, 0], [50] * 6, np.random.default_rng(7))
    assert all((x == y).all() for x, y in zip(a, b))
