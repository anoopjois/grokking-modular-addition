"""Train the 1-layer transformer on (a + b) mod p. Writes runs/<name>/{config.json, metrics.csv, checkpoints/}."""
import argparse
import csv
import dataclasses
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from data import make_dataset, make_split
from model import Transformer

METRIC_COLUMNS = ["step", "train_loss", "test_loss", "train_acc", "test_acc", "param_norm", "lr"]


@dataclass
class Config:
    name: str = "debug"
    p: int = 113
    frac_train: float = 0.3
    seed: int = 0
    data_seed: Optional[int] = None  # None -> same as seed
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512
    lr: float = 1e-3
    wd: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    warmup_steps: int = 10
    n_steps: int = 40_000
    log_every: int = 100
    ckpt_every: int = 500
    device: str = "auto"  # auto -> cuda if available else cpu (MPS has no float64)
    num_threads: int = 0  # >0: torch.set_num_threads(n) (also set OMP_NUM_THREADS); 0 = torch default
    runs_dir: str = "runs"
    overwrite: bool = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() != ""
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


def loss_and_acc(logits, labels):
    """logits: [N, T, p]; only the final position ('=') is used. CE in float64."""
    final = logits[:, -1].to(torch.float64)
    loss = F.cross_entropy(final, labels)
    acc = (final.argmax(dim=-1) == labels).double().mean()
    return loss, acc


@torch.no_grad()
def param_norm(model):
    return torch.sqrt(sum((p.double() ** 2).sum() for p in model.parameters())).item()


def train(cfg: Config) -> Path:
    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    if cfg.num_threads > 0:
        torch.set_num_threads(cfg.num_threads)
    run_dir = Path(cfg.runs_dir) / cfg.name
    if run_dir.exists() and not cfg.overwrite:
        raise FileExistsError(f"{run_dir} exists; pass --overwrite to replace it")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_seed = cfg.seed if cfg.data_seed is None else cfg.data_seed
    x, y = make_dataset(cfg.p)
    train_idx, test_idx = make_split(cfg.p, cfg.frac_train, data_seed)
    x, y = x.to(device), y.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_train, y_train = x[train_idx], y[train_idx]

    set_seed(cfg.seed)
    model = Transformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.d_mlp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=(cfg.beta1, cfg.beta2))
    lr_lambda = lambda s: min(s / cfg.warmup_steps, 1.0)  # s = number of scheduler steps so far
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    meta = dataclasses.asdict(cfg) | {
        "resolved_device": device, "resolved_data_seed": data_seed, "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
        "git_commit": git_commit(), "n_train": len(train_idx), "n_test": len(test_idx),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))

    f = open(run_dir / "metrics.csv", "w", newline="")
    writer = csv.writer(f)
    writer.writerow(METRIC_COLUMNS)

    @torch.no_grad()
    def log(step, lr_used):
        logits = model(x)  # all p^2 inputs at once, then split
        tr_loss, tr_acc = loss_and_acc(logits[train_idx], y[train_idx])
        te_loss, te_acc = loss_and_acc(logits[test_idx], y[test_idx])
        row = [step, tr_loss.item(), te_loss.item(), tr_acc.item(), te_acc.item(), param_norm(model), lr_used]
        writer.writerow(row)
        f.flush()
        return row

    def save(step):
        torch.save({"step": step, "model_state": model.state_dict()}, ckpt_dir / f"step_{step:06d}.pt")

    log(0, 0.0)
    save(0)
    for step in range(1, cfg.n_steps + 1):
        lr_used = opt.param_groups[0]["lr"]
        opt.zero_grad(set_to_none=True)
        loss, _ = loss_and_acc(model(x_train), y_train)
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.n_steps:
            row = log(step, lr_used)
            print(f"step {step:6d}  train_loss {row[1]:.3e}  test_loss {row[2]:.3e}  "
                  f"train_acc {row[3]:.4f}  test_acc {row[4]:.4f}  norm {row[5]:.2f}", flush=True)
        if step % cfg.ckpt_every == 0 or step == cfg.n_steps:
            save(step)
    torch.save({"step": cfg.n_steps, "optimizer_state": opt.state_dict(), "scheduler_state": sched.state_dict()},
               ckpt_dir / "final_optim.pt")
    f.close()
    return run_dir


def parse_args(argv=None) -> Config:
    ap = argparse.ArgumentParser(description=__doc__)
    for fld in dataclasses.fields(Config):
        flag = f"--{fld.name}"
        if fld.type is bool:
            ap.add_argument(flag, action="store_true", default=fld.default)
        elif fld.type == Optional[int]:
            ap.add_argument(flag, type=int, default=fld.default)
        else:
            ap.add_argument(flag, type=fld.type, default=fld.default)
    return Config(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
