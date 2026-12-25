import math

import pytest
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


def test_resume_does_not_replay_the_first_session(tmp_path, monkeypatch):
    # Each resumed session must draw new batches, not repeat the ones the first session saw.
    x = torch.arange(16.0).view(16, 1, 1, 1).expand(16, 3, 32, 32)
    data = torch.utils.data.TensorDataset(x, torch.zeros(16, dtype=torch.long))
    loader = torch.utils.data.DataLoader(data, batch_size=4, shuffle=True, drop_last=True)
    monkeypatch.setattr(train, "get_cifar10_loader", lambda *a, **k: loader)
    seen, loss = [], train.RectifiedFlow.loss

    def spy(self, model, x1, y):
        seen.append(x1[:, 0, 0, 0].tolist())
        return loss(self, model, x1, y)

    monkeypatch.setattr(train.RectifiedFlow, "loss", spy)
    args = ["--model", "DiT-tiny", "--warmup_steps", "1", "--num_workers", "0", "--ckpt_path", str(tmp_path / "c.pt")]
    train.main(args + ["--total_steps", "2"])
    train.main(args + ["--total_steps", "4"])
    assert len(seen) == 4 and seen[:2] != seen[2:]


def test_grad_accumulation_matches_one_big_batch():
    # Two micro-batches of 4 must give the same gradient as one batch of 8 (the loss is a mean).
    from model import build_model

    torch.manual_seed(0)
    model = build_model("DiT-tiny", num_classes=10)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.02)
    x, y = torch.rand(8, 3, 32, 32) * 2 - 1, torch.randint(0, 10, (8,))
    x0, t = torch.randn(8, 3, 32, 32), torch.rand(8)

    def grads(chunks):
        model.zero_grad()
        for idx in chunks:
            xt = (1 - t[idx].view(-1, 1, 1, 1)) * x0[idx] + t[idx].view(-1, 1, 1, 1) * x[idx]
            loss = ((model(xt, t[idx], y[idx]) - (x[idx] - x0[idx])) ** 2).mean() / len(chunks)
            loss.backward()
        return model.final_layer.linear.weight.grad.clone()

    full = grads([slice(0, 8)])
    accumulated = grads([slice(0, 4), slice(4, 8)])
    assert torch.allclose(full, accumulated, atol=1e-6)


def test_smoke_run_with_grad_accumulation(tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train.main(["--smoke_test", "--grad_accum", "2", "--ckpt_path", ckpt])
    assert torch.load(ckpt)["step"] == 6


def test_exported_weights_sample_like_the_full_checkpoint(tmp_path):
    from model import export_ema_weights, load_model_from_checkpoint

    ckpt, weights = str(tmp_path / "ckpt.pt"), str(tmp_path / "weights.pt")
    train.main(["--smoke_test", "--ckpt_path", ckpt])
    export_ema_weights(ckpt, weights)
    a, b = load_model_from_checkpoint(ckpt, "cpu"), load_model_from_checkpoint(weights, "cpu")
    for (name, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(p, q), name
    with pytest.raises(KeyError):
        load_model_from_checkpoint(weights, "cpu", use_ema=False)
