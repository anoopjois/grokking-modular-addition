# Grokking on modular addition

A reproduction of grokking on (a + b) mod 113, following Nanda et al. 2023, "Progress measures for grokking
via mechanistic interpretability". The setup and definitions are in [CLAUDE.md](CLAUDE.md).

## Setup

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## Reproduce

```bash
scripts/run_baseline.sh                        # 40k steps, seed 0, about 45 min on an M-series CPU
.venv/bin/python -m analysis.summarise runs/main_s0
.venv/bin/python -m analysis.plot_curves runs/main_s0
.venv/bin/python scripts/update_readme.py
```

## Results

<!-- AUTO:results -->
_No runs summarised yet._
<!-- /AUTO:results -->

![training curves](runs/main_s0/curves.png)

## Definitions

- **memorisation_step**: first logged step with train_acc >= 0.99.
- **grokking_step**: first logged step with test_acc >= 0.99 that stays >= 0.99 at every later logged step.

Both are computed in `metrics.py` and tested in `tests/test_metrics.py`.
