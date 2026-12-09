"""hybrid with its microstate input set to zero at test time: predictions only (PC4/21; DECISIONS 9 Dec, comparison 4
of the hybrid vs LaBraM follow-up). Run by PC1 (seeds 0-1) and PC3 (seeds 2-4) on their own Study 1 jobs.

    python -m experiments.epilepsy.ablation_msoff --results <NS_RESULTS> --job conf_hybrid_B_r0_f0_s0_pre [...]
        --out-root <new folder> [--data <package>] [--machine PC1] [--device cuda]
    (or --jobs jobs.csv: every conf hybrid job listed for this machine)

Where the trained weights are (code at 62a949d; PC4/21 step 1): a finished job folder keeps progress.pt, saved by
train.fit after EVERY epoch including the last; its "best" entry ({"model": state dict, "attn": attention-pool state
dict}) is the best-validation-epoch state that fit loads back before predicting. Nothing deletes progress.pt
(run_job never calls Progress.clear). Only progress.pt itself is read, never progress.pt.prev (one epoch older).

For each job, into a NEW folder <out-root>/<job id>_msoff/ (refused if it exists):
  1. model code check: models/hybrid.py, models/eegnet.py, models/__init__.py, models/pooling.py,
     experiments/models.py and train.py must be 62a949d's (SHA-256 after CRLF -> LF; MODEL_CODE), else refused.
  2. rebuild hybrid exactly as train.fit (results.json cfg), load best["model"] (maps buffer included) and
     best["attn"]; the job must be done (progress st.done) with gated attention.
  3. self-check: predict val, T1, T2, T3 as trained and compare with the job's own oof / val predictions (largest
     absolute difference over prob and prob_1m ... prob_10m must be <= TOL; refused otherwise). Probabilities only.
  4. predict the same patients with x_ms set to zero (MsOff): the 4 |correlation| traces are then exactly zero, so the
     microstate branch gets a zero input; the EEG branch, the head and the attention pool are unchanged.
  5. write oof_predictions.csv and val_predictions.csv (run_job.oof_table, same columns as the job) and msoff.json
     (source job, machine, commits, progress.pt SHA-256, best epoch, self-check difference, model code hashes).
No metric, no threshold, nothing computed from the labels (rule 14a). The source folder is only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from experiments.epilepsy import jobs as J

SUFFIX = "_msoff"
TOL = 1e-4
MODEL = "hybrid"
TESTS = ("val", "t1", "t2", "t3")
REPO = Path(__file__).resolve().parents[2]
# SHA-256 at 62a949d after CRLF -> LF (git show 62a949d:<file>)
MODEL_CODE = {
    "experiments/models.py": "04dc6dce70d391777f0b1b6f67bd8d6650e27eecc6be33ff83d69a9b8eebb884",
    "experiments/epilepsy/models/__init__.py": "05b1f9e129d615484a99885588d0e21de4b39fa8c5250647ba98853d33497485",
    "experiments/epilepsy/models/hybrid.py": "7f943a78ac43468307057d8f123b5955dee1aee715d047d3cbc1c88dcfdfa66e",
    "experiments/epilepsy/models/eegnet.py": "4bfdda62958a33ee65b344fbca6e436a7c4cdc374e3b365d781ab1bc2e6384c5",
    "experiments/epilepsy/models/pooling.py": "e2a2f0ecb79f548efc22c49502315b3d6a63911c2536e03f60f6857f75a56f2e",
    "experiments/epilepsy/train.py": "b3710d5d115d6405aad58af4c37c3cb65d4ee1269055ed28bffa745ca4053113",
}


class Refused(RuntimeError):
    pass


class MsOff(nn.Module):
    """A trained hybrid whose microstate input (x_ms) is replaced by zeros; everything else is the trained model."""

    def __init__(self, model):
        super().__init__()
        self.inner = model
        self.inputs = model.inputs
        self.embed_dim = model.embed_dim

    @property
    def head(self):
        return self.inner.head

    def embed(self, x, x_ms):
        return self.inner.embed(x, torch.zeros_like(x_ms))

    def forward(self, x, x_ms):
        return self.inner(x, torch.zeros_like(x_ms))


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def model_code_check(repo=REPO) -> dict:
    got = {f: _lf_sha256(Path(repo) / f) for f in MODEL_CODE}
    bad = sorted(f for f in MODEL_CODE if got[f] != MODEL_CODE[f])
    if bad:
        raise Refused(f"model code differs from 62a949d: {', '.join(bad)}")
    return got


def load_trained(src: Path, device="cpu", n_times=512):
    """(job, results.json, Fitted, progress.pt SHA-256) of a finished hybrid job, from progress.pt["best"]."""
    from experiments.epilepsy import train as T
    from experiments.epilepsy.models import AttentionPool, build_model
    res_path, prog = src / "results.json", src / "progress.pt"
    if not res_path.is_file():
        raise Refused(f"{src.name}: not finished (no results.json)")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    job = J.parse_job_id(src.name)
    if res.get("status") != "done" or res.get("job_id") != src.name or job.model != MODEL or job.round != "conf":
        raise Refused(f"{src.name}: not a finished Study 1 confirmation {MODEL} job")
    if not prog.is_file():
        raise Refused(f"{src.name}: no progress.pt (the trained weights are gone)")
    state = torch.load(prog, map_location="cpu", weights_only=False)
    best, st = state.get("best"), state.get("st", {})
    if not st.get("done") or not isinstance(best, dict) or best.get("model") is None or best.get("attn") is None:
        raise Refused(f"{src.name}: progress.pt is not the end state of a finished attention-pool fit")
    rcfg = res.get("cfg", {})
    if rcfg.get("pool") != "attention":
        raise Refused(f"{src.name}: pool {rcfg.get('pool')!r}, not attention")
    cfg = T.make_cfg({**{k: v for k, v in rcfg.items() if k in T.DEFAULTS and k != "maps"}, "device": str(device)})
    maps = best["model"]["maps"].numpy()
    model = build_model(MODEL, n_chans=int(maps.shape[1]), n_times=int(n_times), n_classes=2,
                        dropout=cfg["dropout"])
    model.set_maps(maps)
    model.load_state_dict(best["model"], strict=True)
    attn = AttentionPool(model.embed_dim, cfg["attn_hidden"])
    attn.load_state_dict(best["attn"], strict=True)
    model.to(device).eval()
    attn.to(device).eval()
    fitted = T.Fitted(MODEL, model, attn, cfg, st.get("history", []), st.get("best_epoch"), st.get("best_auc"), 0.0)
    return job, res, fitted, J.sha256(prog)


def _predict_all(fitted, asm) -> dict:
    from experiments.epilepsy import run_job as R
    from experiments.epilepsy import train as T
    return {k: R.predict(T, fitted, asm[k]) for k in TESTS}


def self_check(preds: dict, asm, src: Path) -> float:
    """Largest |difference| between the re-predicted (as trained) and the job's own probabilities."""
    from experiments.epilepsy import run_job as R
    mine = pd.concat([R.oof_table(asm, preds), R.oof_table(asm, preds, tests=("val",))], ignore_index=True)
    theirs = pd.concat([pd.read_csv(src / "oof_predictions.csv", dtype={"pid": str}),
                        pd.read_csv(src / "val_predictions.csv", dtype={"pid": str})], ignore_index=True)
    a = mine.set_index(["pid", "test"]).sort_index()
    b = theirs.set_index(["pid", "test"]).sort_index()
    if not a.index.equals(b.index):
        raise Refused(f"{src.name}: the re-assembled patients differ from the job's predictions")
    return float(np.nanmax(np.abs(a[R.PROB_COLS].to_numpy(float) - b[R.PROB_COLS].to_numpy(float))))


def ablate(src, out_root, data=None, device=None, machine=None) -> Path:
    from experiments.epilepsy import run_job as R
    from experiments.epilepsy import train as T
    src = Path(src)
    out = Path(out_root) / f"{src.name}{SUFFIX}"
    if out.exists():
        raise Refused(f"{out} exists: never overwritten")
    code = model_code_check()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pkg = J.Package(data or os.environ.get("NS_DATA"))
    asm = J.assemble(J.parse_job_id(src.name), pkg)
    _, n_times = T._shape(asm.t1, asm.t1.pids[0], "x")
    job, res, fitted, prog_sha = load_trained(src, device, n_times)
    if res.get("split_lock_sha256") and pkg.lock_sha != res["split_lock_sha256"]:
        raise Refused(f"{src.name}: the package split lock differs from the job's")
    diff = self_check(_predict_all(fitted, asm), asm, src)
    if not diff <= TOL:
        raise Refused(f"{src.name}: re-predicted probabilities differ from the job's by {diff:.2e} (> {TOL})")
    off = T.Fitted(MODEL, MsOff(fitted.model), fitted.attn, fitted.cfg, fitted.history, fitted.best_epoch,
                   fitted.best_val_auc, 0.0)
    preds = _predict_all(off, asm)
    meta = {"what": "hybrid with x_ms set to zero at test time; predictions only (DECISIONS 9 Dec; PC4/21)",
            "source_job": src.name, "source_machine": res.get("machine"), "source_commit": res.get("code"),
            "source_split_lock_sha256": res.get("split_lock_sha256"), "progress_sha256": prog_sha,
            "best_epoch": fitted.best_epoch, "self_check_max_abs_diff": diff, "self_check_tol": TOL,
            "model_code_62a949d": code, "code": R.code_commit(),
            "machine": machine or os.environ.get("NS_MACHINE") or socket.gethostname(), "device": str(device),
            "environment": R.environment(), "created": R.now()}
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.mkdir(parents=True)
    R.oof_table(asm, preds).to_csv(tmp / "oof_predictions.csv", index=False)
    R.oof_table(asm, preds, tests=("val",)).to_csv(tmp / "val_predictions.csv", index=False)
    (tmp / "msoff.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out)
    return out


def job_ids(job=None, jobs_csv=None, machine=None) -> list:
    if job:
        return list(job)
    d = pd.read_csv(jobs_csv, dtype=str)
    d = d[(d["round"] == "conf") & (d["model"] == MODEL)]
    if machine and "machine" in d:
        d = d[d["machine"] == machine]
    return d.job_id.tolist()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--job", nargs="+", help="conf_hybrid_... job IDs (folders under --results)")
    g.add_argument("--jobs", help="jobs.csv: its conf hybrid jobs of --machine")
    ap.add_argument("--results", default=os.environ.get("NS_RESULTS"), help="folder holding the job folders")
    ap.add_argument("--out-root", required=True, help="folder for the new <job id>_msoff folders")
    ap.add_argument("--data", default=None, help="package folder (default NS_DATA)")
    ap.add_argument("--machine", default=os.environ.get("NS_MACHINE"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    ids = job_ids(a.job, a.jobs, a.machine)
    status, done = 0, 0
    for jid in ids:
        try:
            out = ablate(Path(a.results) / jid, a.out_root, a.data, a.device, a.machine)
            meta = json.loads((out / "msoff.json").read_text(encoding="utf-8"))
            done += 1
            print(f"{jid}: written {out.name} (self-check max |diff| {meta['self_check_max_abs_diff']:.1e})")
        except Refused as err:
            print(f"REFUSED {jid}: {err}")
            status = 2
    print(f"{done} / {len(ids)} written")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
