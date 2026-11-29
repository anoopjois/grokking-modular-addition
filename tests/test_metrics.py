import json

import numpy as np

from metrics import grokking_step, memorisation_step, summarise

S = np.arange(0, 1000, 100)


def test_memorisation_first_crossing():
    acc = [0, .5, .98, .99, .7, 1, 1, 1, 1, 1]
    assert memorisation_step(S, acc) == 300  # first hit, even if it dips later


def test_memorisation_never():
    assert memorisation_step(S, [0.5] * 10) is None


def test_grokking_monotone():
    acc = [0, 0, 0, .3, .9, .99, .995, 1, 1, 1]
    assert grokking_step(S, acc) == 500


def test_grokking_dip_then_recover():
    acc = [0, 0, .995, .999, .5, .9, .99, 1, 1, 1]
    assert grokking_step(S, acc) == 600  # not 200: the dip at 400 breaks the run


def test_grokking_never_or_lost_at_end():
    assert grokking_step(S, [0.1] * 10) is None
    assert grokking_step(S, [1] * 9 + [0.98]) is None


def test_grokking_from_start():
    assert grokking_step(S, [1] * 10) == 0


def test_summarise(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(
        {"name": "t", "seed": 0, "resolved_data_seed": 0, "wd": 1.0, "log_every": 100, "n_steps": 300}))
    (tmp_path / "metrics.csv").write_text(
        "step,train_loss,test_loss,train_acc,test_acc,param_norm,lr\n"
        "0,4.7,4.7,0.01,0.01,42,0\n100,0.1,9,0.995,0.05,50,0.001\n"
        "200,0.01,3,1.0,0.6,45,0.001\n300,0.001,0.01,1.0,0.999,30,0.001\n")
    s = summarise(tmp_path)
    assert s["memorisation_step"] == 100 and s["test_acc_at_memorisation"] == 0.05
    assert s["grokking_step"] == 300 and s["grokking_minus_memorisation"] == 200
    assert s["completed"] and s["step_of_max_test_loss"] == 100
    assert s["max_test_acc"] == 0.999 and s["step_of_max_test_acc"] == 300
