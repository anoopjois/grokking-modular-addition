import torch

from train import Config, train


def _run(tmp_path, name, seed):
    cfg = Config(name=name, seed=seed, n_steps=50, log_every=10, ckpt_every=25, runs_dir=str(tmp_path))
    d = train(cfg)
    return (d / "metrics.csv").read_text(), torch.load(d / "checkpoints" / "step_000050.pt")["model_state"]


def test_same_seed_identical(tmp_path):
    csv_a, sd_a = _run(tmp_path, "a", 0)
    csv_b, sd_b = _run(tmp_path, "b", 0)
    assert csv_a == csv_b
    assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)


def test_different_seed_differs(tmp_path):
    csv_a, _ = _run(tmp_path, "a", 0)
    csv_c, _ = _run(tmp_path, "c", 1)
    assert csv_a != csv_c


def test_run_layout(tmp_path):
    cfg = Config(name="x", n_steps=50, log_every=10, ckpt_every=25, runs_dir=str(tmp_path))
    d = train(cfg)
    assert (d / "config.json").exists()
    lines = (d / "metrics.csv").read_text().strip().splitlines()
    assert lines[0] == "step,train_loss,test_loss,train_acc,test_acc,param_norm,lr"
    assert [int(l.split(",")[0]) for l in lines[1:]] == [0, 10, 20, 30, 40, 50]
    ckpts = sorted(p.name for p in (d / "checkpoints").iterdir())
    assert ckpts == ["final_optim.pt", "step_000000.pt", "step_000025.pt", "step_000050.pt"]
