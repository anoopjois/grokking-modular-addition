"""Write summary.json per run and, optionally, aggregate across seeds.

    python -m analysis.summarise runs/main_s0 [runs/... ...]
    python -m analysis.summarise runs/main_s0 runs/wd1_s* runs/wd0_s* --aggregate results/sweep_summary.json

Aggregation groups runs by weight decay. For each group it reports n, median, min and max of
memorisation_step, grokking_step, test_acc_at_memorisation, final_test_acc and max_test_acc. Runs where a step
was never reached (None) are counted in n_missing and left out of the statistics. All runs in a group
must share every training hyperparameter except seed, name, ckpt_every and num_threads.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import summarise

AGG_FIELDS = ["memorisation_step", "grokking_step", "test_acc_at_memorisation", "final_test_acc", "max_test_acc"]
MUST_MATCH = ["p", "frac_train", "d_model", "n_heads", "d_head", "d_mlp", "lr", "wd", "beta1", "beta2",
              "warmup_steps", "n_steps", "log_every"]


def stats(values):
    present = [v for v in values if v is not None]
    if not present:
        return {"n": 0, "n_missing": len(values), "median": None, "min": None, "max": None}
    return {"n": len(present), "n_missing": len(values) - len(present),
            "median": float(np.median(present)), "min": min(present), "max": max(present)}


def aggregate(run_dirs):
    groups = {}
    for d in run_dirs:
        cfg = json.loads((d / "config.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        groups.setdefault(cfg["wd"], []).append((cfg, s))
    out = {"group_by": "wd", "fields": AGG_FIELDS, "groups": {}}
    for wd, items in sorted(groups.items(), reverse=True):
        ref = items[0][0]
        for cfg, _ in items[1:]:
            diff = [k for k in MUST_MATCH if cfg[k] != ref[k]]
            assert not diff, f"{cfg['name']} differs from {ref['name']} in {diff}"
        seeds = [s["seed"] for _, s in items]
        assert len(set(seeds)) == len(seeds), f"duplicate seeds in wd={wd}: {seeds}"
        out["groups"][str(wd)] = {
            "runs": [s["name"] for _, s in items], "seeds": seeds,
            "all_completed": all(s["completed"] for _, s in items),
            **{f: stats([s[f] for _, s in items]) | {"per_run": {s["name"]: s[f] for _, s in items}}
               for f in AGG_FIELDS},
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--aggregate", type=Path, default=None, help="write the cross-seed summary here")
    args = ap.parse_args()
    for d in args.run_dirs:
        s = summarise(d)
        (d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        print(f"{s['name']}: memorisation {s['memorisation_step']}, grokking {s['grokking_step']}, "
              f"final test_acc {s['final_test_acc']:.4f}")
    if args.aggregate:
        agg = aggregate(args.run_dirs)
        args.aggregate.parent.mkdir(parents=True, exist_ok=True)
        args.aggregate.write_text(json.dumps(agg, indent=2) + "\n")
        print(json.dumps({wd: {f: {k: g[f][k] for k in ("n", "n_missing", "median", "min", "max")}
                               for f in AGG_FIELDS} for wd, g in agg["groups"].items()}, indent=2))
