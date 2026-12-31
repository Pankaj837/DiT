"""
Rectified Flow objective + Euler ODE sampler.

Core idea (Liu et al., "Flow Straight and Fast", 2022 / used in SD3, Flux):
  - Draw x0 ~ N(0, I) (noise) and x1 ~ data.
  - Define the straight-line interpolation: x_t = (1 - t) * x0 + t * x1,  t ~ U(0, 1)
  - The "velocity" along this path is constant: v = dx_t/dt = x1 - x0
  - Train a network v_theta(x_t, t, y) to regress this velocity with simple MSE.
  - Sampling = integrating the ODE dx/dt = v_theta(x_t, t, y) from t=0 (noise) to t=1 (data)
    with as few or as many Euler steps as you like. The learned field is the *average* velocity
    of all the straight lines through x_t, so its paths still bend: one step gives a blurry class
    average, and quality improves with more steps.
"""

import torch


class RectifiedFlow:
    def loss(self, model, x1, y):
        """MSE between predicted and target velocity on a random point of the straight path.

        x1: (B, C, H, W) clean images (data), scaled to roughly [-1, 1]
        y:  (B,) integer class labels
        """
        b = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(b, device=x1.device, dtype=x1.dtype)
        t_b = t.view(b, 1, 1, 1)

        x_t = (1 - t_b) * x0 + t_b * x1
        v_target = x1 - x0

        v_pred = model(x_t, t, y)
        return torch.mean((v_pred.float() - v_target.float()) ** 2)

    @torch.no_grad()
    def sample(self, model, shape, y, device, num_steps=50, cfg_scale=1.0, x_init=None):
        """Euler integration of dx/dt = v_theta(x_t, t, y) from t=0 (noise) to t=1 (data).

        shape:     (B, C, H, W)
        y:         (B,) class labels
        num_steps: number of Euler steps (one network evaluation each, two with guidance)
        cfg_scale: 1.0 = plain conditional, > 1.0 = classifier-free guidance
        x_init:    optional starting noise of `shape`; drawn from N(0, I) when omitted

        The model is put in eval mode while sampling and restored to its previous mode after.
        """
        was_training = model.training
        model.eval()
        x = torch.randn(shape, device=device) if x_init is None else x_init.to(device).clone()
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((shape[0],), i * dt, device=device)
            v = model.forward_with_cfg(x, t, y, cfg_scale) if cfg_scale != 1.0 else model(x, t, y)
            x = x + dt * v

        model.train(was_training)
        return x
