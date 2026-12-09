"""PC4/21: hybrid_vs_labram.py (PC1's 9 Dec follow-up) on planted Study 1 folders whose per-fold T1 AUCs, seed values,
T2 / T3 shares and ablation predictions are set by hand. No real data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import hybrid_vs_labram as HL
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG
from experiments.epilepsy import ablation_msoff as AB
from experiments.epilepsy import stats
from test_final_analysis import C62, FOLDS, LAB, LOCK, N_TRAIN, T1, _val, plant_job, side_csv

N_BOOT = 60
NEG = [0.4, 0.6]
POS = {4: [0.7, 0.8], 3: [0.5, 0.7], 2: [0.3, 0.7], 1: [0.3, 0.5], 0: [0.3, 0.35]}
Q = {"hybrid": {0: [4, 3, 3, 2, 4], 1: [3, 3, 4, 2, 3], 2: [4, 2, 3, 3, 4]},
     "labram": {0: [3, 3, 2, 2, 3], 1: [3, 2, 3, 3, 2], 2: [2, 3, 3, 2, 3]},
     "msoff": {0: [2, 3, 1, 2, 2], 1: [3, 1, 2, 2, 3], 2: [1, 2, 3, 2, 2]}}
SEED_OFF = {0: -0.2, 1: 0.2, 2: 0.0, 3: 0.0, 4: 0.0}
T2P = {"hybrid": [0.1, 0.9, 0.95, 0.2], "labram": [0.1, 0.2, 0.3, 0.9], "msoff": [0.1, 0.1, 0.1, 0.1]}
HELD = [0.8, 0.1, 0.3]
TUEP_P = {"hybrid": 0.9, "labram": 0.2, "msoff": 0.9}
MACHINE = HL.STUDY1_MACHINE


def design(kind, r, f, seed_off=0.0):
    pids = FOLDS[r][f]
    neg, pos = [p for p in pids if LAB[p] == 0], [p for p in pids if LAB[p] == 1]
    return {**dict(zip(neg, NEG)), **{p: v + seed_off for p, v in zip(pos, POS[Q[kind][r][f]])}}


def frames(kind, r, f, seed):
    pids = FOLDS[r][f]
    t1 = design(kind, r, f, SEED_OFF[seed])
    oof = [(p, "T1", LAB[p], t1[p]) for p in pids]
    oof += [(f"n{k}", "T2", 0, v) for k, v in enumerate(T2P[kind])]
    oof += [(f"h{k}", "T3", 1, v) for k, v in enumerate(HELD)]
    oof += [(next(p for p in pids if LAB[p] == 1), "T3", 1, TUEP_P[kind])]
    val = [(p, "val", y, s) for p, y, s in _val(f)]
    out = []
    for rows in (oof, val):
        df = pd.DataFrame(rows, columns=["pid", "test", "label", "prob"])
        for m_ in (1, 2, 5, 10):
            df[f"prob_{m_}m"] = df.prob
        out.append(df)
    return out


def plant(job, root, machine=None, t4=False):
    machine = machine or MACHINE[job.seed]
    d = root / job.id
    d.mkdir(parents=True)
    oof, val = frames(job.model, job.repeat, job.fold, job.seed)
    if t4:
        oof = pd.concat([oof, oof.iloc[:1].assign(test="T4")])
    oof.to_csv(d / "oof_predictions.csv", index=False)
    val.to_csv(d / "val_predictions.csv", index=False)
    res = {"status": "done", "job_id": job.id, "machine": machine, "code": {"commit": C62},
           "split_lock_sha256": LOCK, "counts": {"fit": {"n": N_TRAIN}}, "package": {"fake": True},
           "cfg": {"pool": "attention"}}
    (d / "results.json").write_text(json.dumps(res))


def plant_msoff(job, root, machine=None):
    d = root / (job.id + HL.MSOFF)
    d.mkdir(parents=True)
    oof, val = frames("msoff", job.repeat, job.fold, job.seed)
    oof.to_csv(d / "oof_predictions.csv", index=False)
    val.to_csv(d / "val_predictions.csv", index=False)
    meta = {"source_job": job.id, "source_machine": MACHINE[job.seed], "source_commit": {"commit": C62},
            "machine": machine or MACHINE[job.seed], "model_code_62a949d": AB.MODEL_CODE}
    (d / "msoff.json").write_text(json.dumps(meta))


def job_list():
    jl = pd.concat([J.make_job_list("conf", ["hybrid"], ["B"], range(3), range(5), range(5), arms=("pre",)),
                    J.make_job_list("conf", ["labram"], ["A"], range(3), range(5), range(5), arms=("pre",))],
                   ignore_index=True)
    jl["machine"] = jl.seed.map(MACHINE)
    return jl


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("hvl_world")
    jl = job_list()
    jl.to_csv(base / "jobs.csv", index=False)
    for jid in jl.job_id:
        job = J.parse_job_id(jid)
        plant(job, base / "res")
        if job.model == "hybrid":
            plant_msoff(job, base / "abl" / f"pred_{MACHINE[job.seed]}_xfu")
    return {"base": base, "res": base / "res", "jobs": base / "jobs.csv", "abl": base / "abl",
            "side": side_csv(base / "oof_side_variables.csv")}


@pytest.fixture(scope="module")
def result(world):
    m, info = HL.gather([world["res"]], world["jobs"], [world["abl"]])
    return HL.analyse(m, info, world["side"], n_boot=N_BOOT), m, info


@pytest.fixture
def copy(world, tmp_path):
    for k in ("res", "abl"):
        shutil.copytree(world[k], tmp_path / k)
    shutil.copy(world["jobs"], tmp_path / "jobs.csv")
    shutil.copy(world["side"], tmp_path / "side.csv")
    return tmp_path


def mw_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in s[y == 1] for n in s[y == 0]]))


def ens(kind, r, f):
    """Seed mean of the designed T1 probabilities of a fold: {pid: prob}."""
    return {p: float(np.mean([design(kind, r, f, SEED_OFF[k])[p] for k in range(5)])) for p in FOLDS[r][f]}


def side(run, r, f, world):
    d = pd.read_csv(world["side"], dtype={"pid": str})
    d = d[(d.run == run) & (d.repeat == r) & (d.fold == f)]
    return dict(zip(d.pid, d.prob))


def fold_sets(kind, world):
    """{(r, f): {pid: prob}} of a compared version, by hand."""
    out = {}
    for r in range(3):
        for f in range(5):
            if kind in ("hybrid", "labram", "msoff"):
                out[(r, f)] = ens(kind, r, f)
            elif kind.startswith("side"):
                out[(r, f)] = side(kind[-1], r, f, world)
            else:                                                           # "fused B" / "fused A"
                mdl, run = ("hybrid", "B") if kind.endswith("B") else ("labram", "A")
                e, s = ens(mdl, r, f), side(run, r, f, world)
                out[(r, f)] = {p: 0.5 * e[p] + 0.5 * s[p] for p in e}
    return out


def hand_compare(a, b, world):
    A, B = fold_sets(a, world), fold_sets(b, world)
    d = np.array([mw_auc([LAB[p] for p in A[k]], list(A[k].values())) -
                  mw_auc([LAB[p] for p in B[k]], [B[k][p] for p in A[k]]) for k in sorted(A)])
    t = d.mean() / np.sqrt((1 / 15 + 4 / N_TRAIN) * d.var(ddof=1))
    y = np.array([LAB[p] for p in sorted(T1)])
    mat = lambda S: np.column_stack([[next(S[(r, f)][p] for f in range(5) if p in S[(r, f)]) for p in sorted(T1)]
                                     for r in range(3)])                                       # noqa: E731
    bs = stats.bootstrap_diff_ci(y, mat(A), mat(B), "auc", n=N_BOOT)
    return {"diff_mean": d.mean(), "corrected_t": t, "corrected_p": 2 * t_dist.sf(abs(t), 14),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "boot_lo": bs["lo"],
            "boot_hi": bs["hi"], "boot_diff": bs["point"]}


def hand_holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


# ------------------------------------------------------------------------------------------------ gathering
def test_gather_without_scores(world, tmp_path):
    out = tmp_path / "out"
    m, info, res = HL.run([world["res"]], world["jobs"], out, ablation=[world["abl"]])
    assert res is None and len(info["hybrid"]) == len(info["labram"]) == len(info["ablation"]) == 75
    assert sorted(p.name for p in out.iterdir()) == ["gather_report.json", "gather_report.md"]
    g = json.loads((out / "gather_report.json").read_text())
    assert g["comparisons"] == 4 and g["hybrid_B_pre"]["seed_machine"] == {f"s{k} {MACHINE[k]}": 15 for k in range(5)}
    text = (out / "gather_report.md").read_text()
    assert HL.LABEL in text and "auc" not in (text + json.dumps(g)).lower()


# ------------------------------------------------------------------------------------------------ comparisons
@pytest.mark.parametrize("number, a, b", [(1, "hybrid", "labram"), (2, "fused B", "side B"),
                                          (3, "fused A", "side A"), (4, "msoff", "hybrid")])
def test_comparisons_against_hand(result, world, number, a, b):
    c = result[0]["hvl_comparisons"].set_index("number").loc[number]
    h = hand_compare(a, b, world)
    assert c["status"] == "complete" and c["n_folds"] == 15
    for k in ("diff_mean", "corrected_t", "corrected_p", "boot_lo", "boot_hi", "boot_diff"):
        assert c[k] == pytest.approx(h[k]), k
    assert (c["better"], c["worse"]) == (h["better"], h["worse"])


def test_holm_over_four(result):
    c = result[0]["hvl_comparisons"]
    assert c["p_holm"].to_numpy() == pytest.approx(hand_holm(c["corrected_p"]))
    assert set(c.holm_family) == {4} and list(c.a)[0] == "hybrid B pre" and list(c.b)[0] == "labram A pre"


def test_without_ablation_holm_over_three(world):
    m, info = HL.gather([world["res"]], world["jobs"])
    c = HL.analyse(m, info, world["side"], n_boot=N_BOOT)["hvl_comparisons"].set_index("number")
    assert c.loc[4, "status"] == "not possible" and np.isnan(c.loc[4, "p_holm"]) and set(c.holm_family) == {3}
    p = c.loc[[1, 2, 3], "corrected_p"].to_numpy()
    assert c.loc[[1, 2, 3], "p_holm"].to_numpy() == pytest.approx(hand_holm(p))


def test_comparison1_is_merge_run_comparison(result):
    m = result[1]
    r = MG.run_comparison(m, MG.Spec("x", "x", "conf", HL.HYBRID, HL.LABRAM), n_boot=N_BOOT)
    hyb, n = HL.model_t1(m, HL.HYBRID)
    lab, _ = HL.model_t1(m, HL.LABRAM)
    mine = HL.compare("x", hyb, lab, n, N_BOOT)
    for k in ("diff_mean", "corrected_t", "corrected_p", "boot_lo", "boot_hi", "auc_a", "auc_b"):
        assert mine[k] == pytest.approx(r[k])


# ------------------------------------------------------------------------------------------------ descriptive
def test_t1_table(result, world):
    t = result[0]["hvl_t1"].set_index("version")
    assert list(t.index) == ["hybrid B pre", "labram A pre", "side variables B", "side variables A",
                             "side variables B + hybrid B pre", "side variables A + labram A pre",
                             "average of hybrid B pre and labram A pre", "hybrid B pre, microstate input zero"]
    for name, kind in (("hybrid B pre", "hybrid"), ("side variables B + hybrid B pre", "fused B"),
                       ("hybrid B pre, microstate input zero", "msoff")):
        S = fold_sets(kind, world)
        per = [mw_auc([LAB[p] for p in T1], [next(S[(r, f)][p] for f in range(5) if p in S[(r, f)]) for p in T1])
               for r in range(3)]
        assert t.loc[name, "auc"] == pytest.approx(np.mean(per)), name
    h, l = fold_sets("hybrid", world), fold_sets("labram", world)
    per = [mw_auc([LAB[p] for p in T1], [next(0.5 * h[(r, f)][p] + 0.5 * l[(r, f)][p] for f in range(5)
                                              if p in h[(r, f)]) for p in T1]) for r in range(3)]
    assert t.loc["average of hybrid B pre and labram A pre", "auc"] == pytest.approx(np.mean(per))
    assert np.isfinite(t.loc["hybrid B pre", "sens_at_90spec"]) and np.isnan(t.loc["side variables B", "ece"])


def test_t2_t3_side_by_side(result):
    t = result[0]["hvl_t2_t3"].set_index("version")
    assert t.loc["hybrid B pre", "t2_share"] == pytest.approx(0.5) and t.loc["labram A pre", "t2_share"] == 0.25
    assert t.loc["hybrid B pre", "t3_share"] == pytest.approx(6 / 8) and t.loc["labram A pre", "t3_share"] == 1 / 8


def test_agreement_against_hand(result):
    a = result[0]["hvl_agreement"]
    for r in range(3):
        row = a[a.repeat == r].iloc[0]
        hp, lp, flags = [], [], {"both": 0, "hybrid_only": 0, "labram_only": 0, "neither": 0}
        cnt = {lab: dict(flags) for lab in (0, 1)}
        for f in range(5):
            h, l = ens("hybrid", r, f), ens("labram", r, f)
            thr = 0.50 + 0.01 * f                                                   # _val: 90% specificity
            for p in FOLDS[r][f]:
                hp.append(h[p]), lp.append(l[p])
                fh, fl = h[p] >= thr, l[p] >= thr
                key = "both" if fh and fl else "hybrid_only" if fh else "labram_only" if fl else "neither"
                cnt[LAB[p]][key] += 1
        x, y = np.array(hp) - np.mean(hp), np.array(lp) - np.mean(lp)
        assert row.pearson_r == pytest.approx((x @ y) / np.sqrt((x @ x) * (y @ y)))
        for lab, nm in ((1, "epilepsy"), (0, "control")):
            for k, v in cnt[lab].items():
                assert row[f"{nm}_{k}"] == v, (r, nm, k)
    assert a.iloc[-1]["repeat"] == "mean"
    assert a.iloc[-1]["pearson_r"] == pytest.approx(a.iloc[:3]["pearson_r"].astype(float).mean())


def test_outputs_labelled(world, tmp_path):
    cost = tmp_path / "cost.csv"
    pd.DataFrame([{"model": "hybrid", "parameters_total": 1}]).to_csv(cost, index=False)
    out = tmp_path / "out"
    HL.run([world["res"]], world["jobs"], out, world["side"], [world["abl"]], cost, scores=True, n_boot=N_BOOT)
    csvs = sorted(p.name for p in out.glob("*.csv"))
    assert csvs == ["hvl_agreement.csv", "hvl_comparisons.csv", "hvl_cost.csv", "hvl_t1.csv", "hvl_t2_t3.csv"]
    for f in csvs:
        assert (out / f).read_text().splitlines()[0] == f"# {HL.LABEL}"
        assert len(HL.read_table(out / f)) > 0
    assert HL.LABEL in (out / "hvl_report.md").read_text() and "Holm over 4" in (out / "hvl_report.md").read_text()
    assert not any("t4" in c.lower() for f in csvs for c in HL.read_table(out / f).columns)


# ------------------------------------------------------------------------------------------------ refusals
def _unit_on(c, machine, r=0, f=0, s=2):
    for d in (c / "res").iterdir():
        if J.parse_job_id(d.name).unit == f"conf_r{r}_f{f}_s{s}":
            p = d / "results.json"
            p.write_text(json.dumps({**json.loads(p.read_text()), "machine": machine}))


def test_refused_hybrid_from_pc2(copy):
    _unit_on(copy, "PC2")
    with pytest.raises(HL.Refused, match="PC2's exploratory reruns are never used"):
        HL.gather([copy / "res"], copy / "jobs.csv")


def test_refused_explore_folder(copy):
    (copy / "res" / FA.EXPLORE_FOLDER).mkdir()
    with pytest.raises(HL.Refused):
        HL.gather([copy / "res"], copy / "jobs.csv")


def test_refused_study2_or_t4(copy):
    plant_job(J.parse_job_id("s2conf_labram_A_r0_f0_s0_pre"), copy / "res")
    with pytest.raises(HL.Refused, match="Study 2"):
        HL.gather([copy / "res"], copy / "jobs.csv")


def test_refused_t4_row(copy):
    jid = "conf_labram_A_r1_f1_s1_pre"
    shutil.rmtree(copy / "res" / jid)
    plant(J.parse_job_id(jid), copy / "res", t4=True)
    with pytest.raises(HL.Refused, match="t4_early"):
        HL.gather([copy / "res"], copy / "jobs.csv")


def test_refused_missing_version(copy):
    jl = pd.read_csv(copy / "jobs.csv", dtype=str)
    jl[jl.model == "hybrid"].to_csv(copy / "jobs.csv", index=False)
    with pytest.raises(HL.Refused, match="unexpected 75"):                  # labram folders not in the jobs list
        HL.gather([copy / "res"], copy / "jobs.csv")
    for d in (copy / "res").glob("conf_labram_*"):
        shutil.rmtree(d)
    with pytest.raises(HL.Refused, match="does not list labram A pre"):
        HL.gather([copy / "res"], copy / "jobs.csv")


def _abl_dir(c, jid):
    s = J.parse_job_id(jid).seed
    return c / "abl" / f"pred_{MACHINE[s]}_xfu" / (jid + HL.MSOFF)


@pytest.mark.parametrize("what", ["missing", "extra", "machine", "labels", "job"])
def test_refused_ablation(copy, what):
    jid = "conf_hybrid_B_r2_f3_s4_pre"
    d = _abl_dir(copy, jid)
    if what == "missing":
        shutil.rmtree(d)
    elif what == "extra":
        plant_msoff(J.parse_job_id("conf_hybrid_B_r0_f0_s0_scratch"), copy / "abl")
    elif what == "machine":
        meta = json.loads((d / "msoff.json").read_text())
        (d / "msoff.json").write_text(json.dumps({**meta, "machine": "PC2"}))
    elif what == "labels":
        oof = pd.read_csv(d / "oof_predictions.csv")
        oof.loc[0, "label"] = 1 - oof.loc[0, "label"]
        oof.to_csv(d / "oof_predictions.csv", index=False)
    else:
        meta = json.loads((d / "msoff.json").read_text())
        (d / "msoff.json").write_text(json.dumps({**meta, "source_job": "conf_hybrid_B_r2_f3_s3_pre"}))
    with pytest.raises(HL.Refused, match="ablation|msoff|rule 11|labels"):
        HL.gather([copy / "res"], copy / "jobs.csv", [copy / "abl"])


def test_refused_scores_without_side_and_existing_out(world, tmp_path):
    with pytest.raises(HL.Refused, match="side-variables"):
        HL.run([world["res"]], world["jobs"], tmp_path / "a", scores=True)
    (tmp_path / "b").mkdir()
    with pytest.raises(HL.Refused, match="must be new"):
        HL.run([world["res"]], world["jobs"], tmp_path / "b")


def test_cli(world, tmp_path, capsys):
    base = ["--results", str(world["res"]), "--jobs", str(world["jobs"])]
    assert HL.main(base + ["--out", str(tmp_path / "a"), "--ablation", str(world["abl"])]) == 0
    assert "no score computed" in capsys.readouterr().out
    assert HL.main(base + ["--out", str(tmp_path / "b"), "--scores"]) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "b").exists()
