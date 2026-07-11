"""
Rectified Flow objective + Euler ODE sampler.

Core idea (Liu et al., "Flow Straight and Fast", 2022 / used in SD3, Flux):
  - Draw x0 ~ N(0, I) (noise) and x1 ~ data.
  - Define the straight-line interpolation: x_t = (1 - t) * x0 + t * x1,  t ~ U(0, 1)
  - The "velocity" along this path is constant: v = dx_t/dt = x1 - x0
  - Train a network v_theta(x_t, t, y) to regress this velocity with simple MSE.
  - Sampling = integrating the ODE dx/dt = v_theta(x_t, t, y) from t=0 (noise) to t=1 (data)
    with as few or as many Euler steps as you like. Because the *target* path is straight,
    the *learned* field tends to be much straighter than a DDPM score field, so you need far
    fewer integration steps to get a good sample. That's the whole selling point.
"""

import torch


class RectifiedFlow:
    def __init__(self, sigma_min=0.0):
        self.sigma_min = sigma_min  # kept for API symmetry / future noise-floor tricks

    def loss(self, model, x1, y):
        """
        x1: (B, C, H, W) clean images (data)
        y:  (B,) class labels
        """
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device, dtype=x1.dtype)
        t_broadcast = t.view(B, 1, 1, 1)

        x_t = (1 - t_broadcast) * x0 + t_broadcast * x1
        v_target = x1 - x0

        v_pred = model(x_t, t, y)
        return torch.mean((v_pred - v_target) ** 2)

    @torch.no_grad()
    def sample(self, model, shape, y, device, num_steps=50, cfg_scale=1.0):
        """
        Euler integration of dx/dt = v_theta(x_t, t, y) from t=0 to t=1.
        shape: (B, C, H, W)
        y: (B,) class labels
        num_steps: fewer steps = faster, but for RF quality degrades much more gracefully
                   than for a standard DDPM/score model -- this is the thing you should
                   sweep and plot for your writeup (1, 2, 4, 8, 50 steps).
        cfg_scale: 1.0 = no guidance (plain conditional), >1.0 = classifier-free guidance.
        """
        model.eval()
        x = torch.randn(shape, device=device)
        dt = 1.0 / num_steps
        ts = torch.linspace(0, 1, num_steps + 1, device=device)[:-1]

        for t_scalar in ts:
            t = torch.full((shape[0],), t_scalar.item(), device=device)
            if cfg_scale != 1.0:
                v = model.forward_with_cfg(x, t, y, cfg_scale)
            else:
                v = model(x, t, y)
            x = x + dt * v

        model.train()
        return x
