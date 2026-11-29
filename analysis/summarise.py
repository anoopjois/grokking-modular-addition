"""Compute summary.json for one or more runs.  Usage: python -m analysis.summarise runs/main_s0 [...]"""
import json
import sys
from pathlib import Path

from metrics import summarise

if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        s = summarise(d)
        (d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        print(json.dumps(s, indent=2))
