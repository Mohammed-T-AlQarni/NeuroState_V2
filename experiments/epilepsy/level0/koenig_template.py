"""Koenig 2002 A-D microstate template on our 19 channels (PC4; ops prompt PC4/02 step 1b, DECISIONS 3 Dec).

The fold maps of level0.microstate_lr.fit_fold_maps are put in Koenig 2002 A-D order with this template.

Source: MICROSTATELAB (Nagabhushan Kalburgi et al. 2024, Brain Topography 37:621-645), file
Templates/Koenig2002.set at the commit below; maps from Koenig et al. 2002, NeuroImage 16:41-48.
That repository declares NO licence, so the template is NOT committed here (the same rule as in
NeuroState-Microstates, THIRD_PARTY_NOTICES.md section 3). Each PC makes its local copy once:

    python -m experiments.epilepsy.level0.koenig_template --fetch              (downloads the pinned file)
    python -m experiments.epilepsy.level0.koenig_template --fetch --set <path> (uses a copy already on disk)

which checks the SHA-256 of the .set file, takes the 4-class solution MSMaps(4), maps its 21 channels to CH19
(T3/T4/T5/T6 names as in the file; A1 and A2 dropped), average-references the 19 channels once and writes
<NS_WORKSPACE>/epilepsy/templates/koenig2002_19ch.json (or the file named by NS_KOENIG).
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from experiments.epilepsy.level0.common import CH19

SOURCE = {
    "repository": "https://github.com/ThomasKoenigBern/microstates",
    "commit": "3e142e326078fb189848d97def048d91704e5419",
    "path": "Templates/Koenig2002.set",
    "url": "https://raw.githubusercontent.com/ThomasKoenigBern/microstates/"
           "3e142e326078fb189848d97def048d91704e5419/Templates/Koenig2002.set",
    "sha256": "56244c3009e212d01c64288b539c35769d2be560e29fdcddab05d78f303e0f8c",
    "licence": "none declared (not redistributed)",
    "citation": "Koenig et al. 2002, NeuroImage 16:41-48, doi:10.1006/nimg.2002.1070",
}
LABELS = ["A", "B", "C", "D"]
FILE_NAME = "koenig2002_19ch.json"


def default_path() -> Path:
    if os.environ.get("NS_KOENIG"):
        return Path(os.environ["NS_KOENIG"])
    ws = os.environ.get("NS_WORKSPACE")
    if not ws:
        raise RuntimeError("NS_WORKSPACE is not set: can't locate the Koenig template (or set NS_KOENIG)")
    return Path(ws) / "epilepsy" / "templates" / FILE_NAME


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def average_reference(maps) -> np.ndarray:
    m = np.asarray(maps, dtype=np.float64)
    return m - m.mean(axis=-1, keepdims=True)


def convert(set_path) -> dict:
    """Koenig2002.set -> {maps [4, 19] average-referenced, labels, channel_order, source...}."""
    import scipy.io as sio
    sha = _sha256(set_path)
    if sha != SOURCE["sha256"]:
        raise ValueError(f"{set_path}: SHA-256 {sha} is not the pinned {SOURCE['sha256']}")
    m = sio.loadmat(set_path, squeeze_me=True, struct_as_record=False)
    entry = np.atleast_1d(m["msinfo"].MSMaps)[4 - 1]          # MSMaps(4) = the 4-class solution
    maps = np.atleast_2d(np.asarray(entry.Maps, dtype=np.float64))
    labels = [str(x) for x in np.atleast_1d(entry.Labels)]
    chans = [str(c.labels).upper() for c in np.atleast_1d(m["chanlocs"])]
    if maps.shape != (4, len(chans)) or labels != LABELS:
        raise ValueError(f"unexpected template: maps {maps.shape}, labels {labels}")
    missing = [c for c in CH19 if c not in chans]
    if missing:
        raise ValueError(f"template lacks channels {missing}")
    maps19 = average_reference(maps[:, [chans.index(c) for c in CH19]])
    return {"name": "Koenig2002", "labels": labels, "channel_order": list(CH19),
            "reference": "average of the 19 channels (A1, A2 dropped)",
            "maps": maps19.tolist(), "dropped_channels": [c for c in chans if c not in CH19],
            "source": dict(SOURCE, source_sha256=sha)}


def fetch(set_path=None, out=None) -> Path:
    """Download (or take) the pinned .set, convert, write the local JSON. Never writes into the repository."""
    out = Path(out) if out else default_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    if set_path is None:
        set_path = out.parent / "Koenig2002.set"
        if not set_path.is_file():
            urllib.request.urlretrieve(SOURCE["url"], set_path)
    d = convert(set_path)
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return out


def load_template(path=None) -> np.ndarray:
    """[4, 19] A-D maps in CH19 order, average-referenced. Refuses a file not made from the pinned source."""
    path = Path(path) if path else default_path()
    if not path.is_file():
        raise FileNotFoundError(f"Koenig template not found at {path}: run "
                                "`python -m experiments.epilepsy.level0.koenig_template --fetch` once on this PC")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("source", {}).get("source_sha256") != SOURCE["sha256"] or d.get("channel_order") != list(CH19) \
            or d.get("labels") != LABELS:
        raise ValueError(f"{path} was not made from the pinned Koenig2002.set for CH19")
    maps = np.asarray(d["maps"], dtype=np.float64)
    if maps.shape != (4, 19) or np.abs(maps.mean(axis=1)).max() > 1e-9:
        raise ValueError(f"{path}: maps are not [4, 19] average-referenced")
    return maps


def synthetic_template() -> np.ndarray:
    """Stand-in for FAKE packages only (tests on a PC without the local copy): four fixed, distinct
    average-referenced topographies. Never used for a real package."""
    rng = np.random.default_rng(2002)
    return average_reference(rng.standard_normal((4, len(CH19))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="make the local JSON copy")
    ap.add_argument("--set", default=None, help="use this Koenig2002.set instead of downloading")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.fetch:
        p = fetch(a.set, a.out)
        print(f"wrote {p}")
    p = Path(a.out) if a.out else default_path()
    maps = load_template(p)
    print(f"{p}: maps {maps.shape}, labels {LABELS}, source sha256 {SOURCE['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
