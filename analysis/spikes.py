"""Detect loss spikes after grokking.  Usage: python -m analysis.spikes runs/main_s0 runs/wd1_s* --out results/spikes.json

Rule: among logged steps at or after a run's grokking_step, flag steps where
train_loss > SPIKE_FACTOR x (median train_loss over those steps). Flagged steps no more than MERGE_GAP apart
form one event. For each event: first/last flagged step, peak train/test loss, min train/test accuracy.
Runs that never grok are skipped. This only detects; it does not claim a mechanism."""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import read_metrics, summarise

SPIKE_FACTOR = 100
MERGE_GAP = 500


def spikes(run_dir):
    m, s = read_metrics(Path(run_dir) / "metrics.csv"), summarise(run_dir)
    g = s["grokking_step"]
    if g is None:
        return None
    after = m["step"] >= g
    st = m["step"][after]
    tr = m["train_loss"][after]
    base = float(np.median(tr))
    flagged = st[tr > SPIKE_FACTOR * base]
    groups = []
    for x in flagged:
        if groups and x - groups[-1][-1] <= MERGE_GAP:
            groups[-1].append(int(x))
        else:
            groups.append([int(x)])
    events = []
    for gp in groups:
        w = (m["step"] >= gp[0]) & (m["step"] <= gp[-1])
        events.append({"start": gp[0], "end": gp[-1],
                       "peak_train_loss": float(m["train_loss"][w].max()),
                       "peak_test_loss": float(m["test_loss"][w].max()),
                       "min_train_acc": float(m["train_acc"][w].min()),
                       "min_test_acc": float(m["test_acc"][w].min())})
    return {"run": s["name"], "seed": s["seed"], "wd": s["wd"], "grokking_step": g,
            "median_train_loss_after_grokking": base,
            "min_train_acc_after_grokking": float(m["train_acc"][after].min()),
            "min_test_acc_after_grokking": float(m["test_acc"][after].min()), "events": events}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", default="results/spikes.json")
    a = ap.parse_args()
    runs = [r for r in map(spikes, a.run_dirs) if r is not None]
    out = {"rule": f"train_loss > {SPIKE_FACTOR} x median post-grokking train_loss; events merged within "
                   f"{MERGE_GAP} steps", "spike_factor": SPIKE_FACTOR, "merge_gap": MERGE_GAP, "runs": runs}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    for r in runs:
        print(r["run"], [(e["start"], f"{e['peak_train_loss']:.2g}", round(e["min_test_acc"], 4)) for e in r["events"]])
