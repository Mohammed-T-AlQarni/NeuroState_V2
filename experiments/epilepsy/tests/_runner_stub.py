"""Stand-in for PC2's train.py (tests only): same two functions, fit / predict_patients.

Logistic regression on the log mean power of each channel, trained for cfg["max_epochs"] epochs of SGD over a
random draw of windows per patient (read with windows_at, like train.py), saving progress after every epoch.
NS_STUB_CRASH_AFTER_EPOCH=k makes the process die (os._exit) right after saving epoch k, to test resume.
Also a stand-in for PC4's microstate map fitting (fit_maps) that records which patients it saw.
"""
import os

import numpy as np
import pandas as pd

DEFAULTS = {"pool": "attention", "max_epochs": 4,   # pool as train.DEFAULTS (PC4/08); the stub itself ignores it
 "lr": 0.1, "batch": 64, "draws": 8}
SEEN_BY_MAPS = []


def _feat(w):
    return np.log(np.mean(w.astype(np.float64) ** 2, axis=(0, 2)) + 1e-6)      # [channels]


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit(model_name, train, val, cfg, progress):
    n_ch = cfg.get("n_chans", 19)
    state = progress.load() if progress is not None else None
    if state is None:
        rng = np.random.default_rng(cfg["seed"])
        state = {"epoch": 0, "w": np.zeros(n_ch), "b": 0.0, "rng": rng.bit_generator.state, "best": -1.0,
                 "finished": False}
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    w, b = state["w"].copy(), state["b"]
    for epoch in range(state["epoch"], cfg["max_epochs"]):
        X, y = [], []
        for pid, lab in zip(train.pids, train.labels):
            n = train.n_windows(pid)
            idx = rng.choice(n, size=min(cfg["draws"], n), replace=False)
            X.append(_feat(train.windows_at(pid, idx, "x")))
            y.append(lab)
        X, y = np.array(X), np.array(y, float)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        p = _sigmoid(Z @ w + b)
        w -= cfg["lr"] * Z.T @ (p - y) / len(y)
        b -= cfg["lr"] * float(np.mean(p - y))
        state.update(epoch=epoch + 1, w=w.copy(), b=b, rng=rng.bit_generator.state, mu=mu, sd=sd,
                     finished=epoch + 1 == cfg["max_epochs"])
        if progress is not None:
            progress.save(state)
        if os.environ.get("NS_STUB_CRASH_AFTER_EPOCH") == str(epoch + 1):
            os._exit(3)
    return {"w": state["w"], "b": state["b"], "mu": state["mu"], "sd": state["sd"], "model": model_name,
            "maps": cfg.get("maps")}


def predict_patients(fitted, patients, first_minutes=()):
    def score(ps):
        out = []
        for pid in ps.pids:
            z = (_feat(ps.windows(pid, "x")) - fitted["mu"]) / fitted["sd"]
            out.append(float(_sigmoid(z @ fitted["w"] + fitted["b"])))
        return out
    df = pd.DataFrame({"pid": patients.pids, "prob": score(patients)})
    for m in first_minutes:
        df[f"prob_{m}m"] = score(patients.first_minutes(m))
    return df


def fit_maps(fit_set, seed):
    """Stand-in for PC4's map fitting: 4 normalised mean topographies of the fit patients' x_ms windows."""
    SEEN_BY_MAPS.append(list(fit_set.pids))
    rng = np.random.default_rng(seed)
    topo = np.stack([fit_set.windows_at(p, [0], "x_ms")[0].mean(axis=1) for p in fit_set.pids])
    maps = np.stack([topo[rng.choice(len(topo), 3)].mean(0) + k for k in range(4)])
    return maps / np.linalg.norm(maps, axis=1, keepdims=True)
