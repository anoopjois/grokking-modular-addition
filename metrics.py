"""Read metrics.csv and compute memorisation / grokking steps (definitions in CLAUDE.md)."""
import csv
import json
from pathlib import Path

import numpy as np

THRESHOLD = 0.99


def read_metrics(path):
    """metrics.csv -> dict of column name -> numpy array (step as int, rest as float)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    cols["step"] = cols["step"].astype(int)
    return cols


def memorisation_step(steps, train_acc, thr=THRESHOLD):
    """First logged step with train_acc >= thr, else None."""
    hits = np.flatnonzero(np.asarray(train_acc) >= thr)
    return int(steps[hits[0]]) if len(hits) else None


def grokking_step(steps, test_acc, thr=THRESHOLD):
    """First logged step from which test_acc >= thr holds for every remaining logged step, else None."""
    ok = np.asarray(test_acc) >= thr
    if not ok[-1]:
        return None
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    return int(steps[i])


def summarise(run_dir):
    run_dir = Path(run_dir)
    m = read_metrics(run_dir / "metrics.csv")
    cfg = json.loads((run_dir / "config.json").read_text())
    steps = m["step"]
    mem = memorisation_step(steps, m["train_acc"])
    grok = grokking_step(steps, m["test_acc"])
    at = lambda s, col: float(m[col][steps == s][0]) if s is not None else None
    return {
        "name": cfg["name"],
        "seed": cfg["seed"],
        "data_seed": cfg["resolved_data_seed"],
        "wd": cfg["wd"],
        "threshold": THRESHOLD,
        "log_every": cfg["log_every"],
        "final_step": int(steps[-1]),
        "completed": int(steps[-1]) == cfg["n_steps"],
        "memorisation_step": mem,
        "test_acc_at_memorisation": at(mem, "test_acc"),
        "grokking_step": grok,
        "grokking_minus_memorisation": grok - mem if grok is not None and mem is not None else None,
        "final_train_acc": float(m["train_acc"][-1]),
        "final_test_acc": float(m["test_acc"][-1]),
        "max_test_acc": float(m["test_acc"].max()),
        "step_of_max_test_acc": int(steps[m["test_acc"].argmax()]),
        "final_train_loss": float(m["train_loss"][-1]),
        "final_test_loss": float(m["test_loss"][-1]),
        "final_param_norm": float(m["param_norm"][-1]),
        "max_test_loss": float(m["test_loss"].max()),
        "step_of_max_test_loss": int(steps[m["test_loss"].argmax()]),
    }
