"""Progress saving and resume for one job (ops repo shared/INTERFACES.md; PC3 owns this file).

    progress = Progress(NS_RESULTS / job_id / "progress.pt")
    progress.save(state)      after every epoch: model, optimiser, scheduler, epoch, best score ... (a dict)
    state = progress.load()   None if there is no resume point

save() adds every RNG state (Python, NumPy global, torch CPU, torch CUDA) under "_rng" unless the caller already
put one there; load(restore_rng=True) puts them back. Writes are atomic: the state goes to a temporary file in the
same folder, is flushed to disk (fsync), the previous resume point is kept as progress.pt.prev, and only then the
new file is renamed into place. A crash at any moment leaves either the old or the new state, never a broken one;
load() falls back to .prev if the main file can't be read.
"""
from __future__ import annotations

import io
import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_states() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_states(s: dict):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


class Progress:
    def __init__(self, path):
        self.path = Path(path)
        self.prev = self.path.with_name(self.path.name + ".prev")
        self.saves = 0

    def save(self, state: dict):
        if not isinstance(state, dict):
            raise TypeError("progress.save expects a dict")
        state = dict(state)
        state.setdefault("_rng", rng_states())
        buf = io.BytesIO()
        torch.save(state, buf)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            fh.write(buf.getbuffer())
            fh.flush()
            os.fsync(fh.fileno())
        if self.path.exists():
            os.replace(self.path, self.prev)
        os.replace(tmp, self.path)
        self.saves += 1

    def _read(self, p):
        return torch.load(p, map_location="cpu", weights_only=False)

    def load(self, restore_rng=False):
        for p in (self.path, self.prev):
            if p.is_file():
                try:
                    state = self._read(p)
                except Exception:      # unreadable (e.g. disk error): try the previous resume point
                    continue
                if restore_rng and "_rng" in state:
                    set_rng_states(state["_rng"])
                return state
        return None

    def exists(self) -> bool:
        return self.path.is_file() or self.prev.is_file()

    def clear(self):
        for p in (self.path, self.prev):
            if p.exists():
                p.unlink()
