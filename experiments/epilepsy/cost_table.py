"""Cost table for the hybrid vs LaBraM follow-up (PC4/21; DECISIONS 9 Dec): parameters, model file size, CPU and GPU
minutes to score one 14-minute recording. No data and no labels are read: the inputs are random windows.

    python -m experiments.epilepsy.cost_table --out cost_table.csv [--reps 5] [--no-gpu]

Per model (`hybrid` and `labram`, each with the gated attention pool of Study 1):
  - parameters of the network, of the attention pool, and both;
  - file size: torch.save of {"model": state dict, "attn": state dict} (the weights a finished job keeps);
  - time to score one 14-minute recording = 210 windows of 4 s (19 x 512 at 128 Hz; hybrid also gets its 2-20 Hz
    band): window embeddings in batches of train.DEFAULTS["predict_batch"], then the attention pool, in eval mode, as
    train.predict_patients. One warm-up run, then the median of --reps runs. Reading and filtering the EEG are not
    included (the same for both models).
LaBraM is built with random weights (pretrained=False): the same architecture and size as the published weights.
"""
from __future__ import annotations

import argparse
import io
import platform
import time

import numpy as np
import pandas as pd
import torch

MODELS = (("hybrid", "hybrid B pre"), ("labram", "labram A pre"))
MINUTES = 14
WIN_S = 4
N_WINDOWS = MINUTES * 60 // WIN_S                      # 210
N_CHANS, N_TIMES = 19, 512
NOTE = "random input; EEG reading and filtering not included; median of reps after one warm-up"


def build(name):
    from experiments.epilepsy import train as T
    from experiments.epilepsy.models import AttentionPool, build_model
    if name == "labram":
        model = build_model(name, n_chans=N_CHANS, n_times=N_TIMES, n_classes=2, pretrained=False,
                            in_uv=T.FM_IN_UV, amp=False)
    else:
        model = build_model(name, n_chans=N_CHANS, n_times=N_TIMES, n_classes=2, dropout=T.DEFAULTS["dropout"])
    if hasattr(model, "set_maps"):
        model.set_maps(np.random.default_rng(0).standard_normal((4, N_CHANS)).astype(np.float32))
    attn = AttentionPool(model.embed_dim, T.DEFAULTS["attn_hidden"])
    return model.eval(), attn.eval()


def n_params(m) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def file_bytes(model, attn) -> int:
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "attn": attn.state_dict()}, buf)
    return len(buf.getvalue())


@torch.no_grad()
def score_once(model, attn, xs, device) -> float:
    from experiments.epilepsy import train as T
    from experiments.epilepsy.models import pool
    b = T.DEFAULTS["predict_batch"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = [T._forward(model, model.inputs, [x[i:i + b].to(device) for x in xs], embed=True).float()
            for i in range(0, N_WINDOWS, b)]
    p = pool(torch.cat(outs), "attention", attn)
    float(p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def timing(model, attn, device, reps) -> float:
    model.to(device), attn.to(device)
    g = torch.Generator().manual_seed(0)
    xs = [torch.randn((N_WINDOWS, N_CHANS, N_TIMES), generator=g) * 20.0 for _ in model.inputs]
    score_once(model, attn, xs, device)                               # warm-up
    return float(np.median([score_once(model, attn, xs, device) for _ in range(reps)]))


def table(reps=5, gpu=True) -> pd.DataFrame:
    rows = []
    cuda = gpu and torch.cuda.is_available()
    for name, version in MODELS:
        model, attn = build(name)
        row = {"model": name, "version": version, "parameters_network": n_params(model),
               "parameters_attention_pool": n_params(attn), "parameters_total": n_params(model) + n_params(attn),
               "file_bytes": file_bytes(model, attn), "recording_minutes": MINUTES, "windows": N_WINDOWS}
        cpu_s = timing(model, attn, torch.device("cpu"), reps)
        row.update(cpu_seconds=cpu_s, cpu_minutes=cpu_s / 60, cpu=platform.processor() or platform.machine(),
                   cpu_threads=torch.get_num_threads())
        if cuda:
            gpu_s = timing(model, attn, torch.device("cuda"), reps)
            row.update(gpu_seconds=gpu_s, gpu_minutes=gpu_s / 60, gpu=torch.cuda.get_device_name(0))
        else:
            row.update(gpu_seconds=np.nan, gpu_minutes=np.nan, gpu="none")
        row.update(torch=torch.__version__, reps=reps, note=NOTE)
        rows.append(row)
        model.cpu(), attn.cpu()
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args(argv)
    df = table(a.reps, not a.no_gpu)
    df.to_csv(a.out, index=False)
    print(df[["model", "parameters_total", "file_bytes", "cpu_seconds", "gpu_seconds"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
