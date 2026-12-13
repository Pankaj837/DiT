import math

import torch

import sample
import train


def test_cosine_lr_schedule():
    assert train.cosine_lr_factor(0, 10, 100) == 0.0
    assert train.cosine_lr_factor(5, 10, 100) == 0.5
    assert train.cosine_lr_factor(10, 10, 100) == 1.0
    assert math.isclose(train.cosine_lr_factor(55, 10, 100), 0.5, abs_tol=1e-9)
    assert math.isclose(train.cosine_lr_factor(100, 10, 100), 0.0, abs_tol=1e-9)
    assert math.isclose(train.cosine_lr_factor(200, 10, 100), 0.0, abs_tol=1e-9)  # never negative past the end


def test_ema_decay_warmup():
    assert train.ema_decay_at(0, 0.9999, warmup=False) == 0.9999
    assert train.ema_decay_at(0, 0.9999, warmup=True) == 0.1
    assert train.ema_decay_at(10**7, 0.9999, warmup=True) == 0.9999


def test_update_ema_moves_towards_model():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    torch.nn.init.zeros_(a.weight)
    torch.nn.init.ones_(b.weight)
    train.update_ema(a, b, decay=0.75)
    assert torch.allclose(a.weight, torch.full_like(a.weight, 0.25))


def test_smoke_run_checkpoints_resumes_and_samples(tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train.main(["--smoke_test", "--ckpt_path", ckpt])
    state = torch.load(ckpt)
    assert state["step"] == 6 and state["model_name"] == "DiT-tiny"

    # Same command again resumes at the finished step and does not train further.
    train.main(["--smoke_test", "--ckpt_path", ckpt])
    assert torch.load(ckpt)["step"] == 6

    out = tmp_path / "samples"
    sample.main(["--ckpt_path", ckpt, "--out_dir", str(out), "--steps", "1", "2", "--n_per_class", "2"])
    assert sorted(p.name for p in out.iterdir()) == ["steps_001.png", "steps_002.png"]
