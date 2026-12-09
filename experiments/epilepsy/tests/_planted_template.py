"""Test helper: plant a study template file and pin its SHA-256 (tests only; the real file is never in git)."""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.epilepsy import study_template as ST
from experiments.epilepsy.level0.common import CH19


def planted_maps(seed=0) -> np.ndarray:
    m = np.random.default_rng(seed).standard_normal((4, len(CH19)))
    return m - m.mean(axis=1, keepdims=True)


def plant(folder, monkeypatch, seed=0, pin=True):
    """Write <folder>/study_template.json, point NS_STUDY_TEMPLATE at it and (pin=True) make its SHA-256 the pinned
    one, and the SHA-256 of its 10-channel restriction (study_template.restrict_maps, t4 jobs) the pinned
    TEMPLATE10_SHA256. Returns (maps [4, 19], sha256 of the file)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    maps = planted_maps(seed)
    path = folder / ST.FILE_NAME
    path.write_text(json.dumps({"name": "planted test template", "channel_order": list(CH19),
                                "maps": maps.tolist()}), encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("NS_STUDY_TEMPLATE", str(path))
    if pin:
        monkeypatch.setattr(ST, "TEMPLATE_SHA256", sha)
        monkeypatch.setattr(ST, "TEMPLATE10_SHA256", ST.maps10_sha256(ST.restrict_maps(maps)))
    return maps, sha
