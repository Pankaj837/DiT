import torch

from model import build_model
from rf import RectifiedFlow


class ConstantVelocity(torch.nn.Module):
    """dx/dt = c everywhere: the exact solution from t=0 to t=1 is x1 = x0 + c."""

    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x, t, y):
        return torch.full_like(x, self.c)

    def forward_with_cfg(self, x, t, y, cfg_scale):
        return self.forward(x, t, y)


def test_euler_sampler_is_exact_for_constant_velocity():
    x0 = torch.randn(3, 3, 32, 32)
    y = torch.zeros(3, dtype=torch.long)
    for n_steps in (1, 2, 8, 50):
        x1 = RectifiedFlow().sample(ConstantVelocity(0.5), x0.shape, y, "cpu", num_steps=n_steps, x_init=x0)
        assert torch.allclose(x1, x0 + 0.5, atol=1e-5)


def test_sampler_does_not_modify_x_init_and_restores_mode():
    model = build_model("DiT-tiny", num_classes=10).train()
    x0 = torch.randn(2, 3, 32, 32)
    x0_copy = x0.clone()
    RectifiedFlow().sample(model, x0.shape, torch.tensor([1, 2]), "cpu", num_steps=2, cfg_scale=1.5, x_init=x0)
    assert torch.equal(x0, x0_copy)
    assert model.training
    model.eval()
    RectifiedFlow().sample(model, x0.shape, torch.tensor([1, 2]), "cpu", num_steps=2, x_init=x0)
    assert not model.training


def test_loss_target_is_straight_line_velocity():
    # A model that always predicts 0 has loss E[(x1 - x0)^2] = E[x1^2] + 1 for x0 ~ N(0, I).
    torch.manual_seed(0)
    x1 = torch.full((256, 3, 32, 32), 0.5)
    zero = ConstantVelocity(0.0)
    loss = RectifiedFlow().loss(zero, x1, torch.zeros(256, dtype=torch.long))
    assert abs(loss.item() - 1.25) < 0.01


def test_loss_backpropagates_into_the_model():
    model = build_model("DiT-tiny", num_classes=10)
    loss = RectifiedFlow().loss(model, torch.rand(4, 3, 32, 32) * 2 - 1, torch.randint(0, 10, (4,)))
    loss.backward()
    assert model.final_layer.linear.weight.grad.abs().sum() > 0
