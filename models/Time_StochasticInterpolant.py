"""Stochastic interpolant for route-conditioned temporal refinement."""

import torch
import torch.nn as nn

from models.TimeNet import TimeNet


class TimeStochasticInterpolant(nn.Module):
    """Learn and integrate a temporal bridge from a prior to real log pace."""

    def __init__(self, si_steps, lambda_gamma, channel_size, cond_dim, residual_num=2):
        super().__init__()
        self.si_steps = si_steps
        self.lambda_gamma = float(lambda_gamma)
        self.residual_num = int(residual_num)
        self.gamma_power = 0.5
        self.VNet = TimeNet(channel_size, cond_dim, self.residual_num)
        self.ENet = TimeNet(channel_size, cond_dim, self.residual_num)

    def gamma_t(self, t):
        """Return the bell-shaped stochastic-interpolation noise scale."""
        base = t * (1 - t)
        return (self.lambda_gamma * (base ** self.gamma_power)).reshape(-1, 1, 1)

    def g_g_der(self, t):
        """Return the derivative of half the squared noise scale."""
        f = self.gamma_power
        base = t * (1 - t)
        base_prime = 1 - 2 * t
        return ((self.lambda_gamma ** 2) * f * (base ** (2 * f - 1)) * base_prime).reshape(-1, 1, 1)

    def loss_si(self, cond, y0, y1):
        """Compute velocity and noise objectives for paired temporal states.

        ``cond`` is ``[B, L, C]`` and both ``y0`` and ``y1`` are ``[B, L, 1]``.
        """
        batch_size = y0.shape[0]
        # Midpoint time sampling avoids singular gamma values at t=0 and t=1.
        t = torch.randint(1, self.si_steps + 1, (batch_size,), device=y0.device).float() / self.si_steps
        t -= 0.5 / self.si_steps
        t_ = t.view(batch_size, 1, 1)
        gamma_t = self.gamma_t(t)

        z = torch.randn_like(y0)
        yt = (1.0 - t_) * y0 + t_ * y1 + gamma_t * z
        vt = self.VNet(yt, t, cond)
        et = self.ENet(yt, t, cond)
        dy = y1 - y0

        loss_v = (0.5 * vt ** 2 - dy * vt).mean()
        loss_e = (0.5 * et ** 2 - z * et).mean()
        return loss_v + loss_e, loss_v, loss_e

    def forward(self, cond, y0, y1):
        """Alias the training-time stochastic-interpolant objective."""
        return self.loss_si(cond, y0, y1)

    def drift(self, y, t, cond, eps=1e-6):
        """Combine learned velocity and score estimates into the ODE drift."""
        vt = self.VNet(y, t, cond)
        et = self.ENet(y, t, cond)
        s_data = -et / (self.gamma_t(t) + eps)
        return vt - self.g_g_der(t) * s_data

    def ode(self, y_init, cond):
        """Integrate the probability-flow ODE with explicit Euler steps."""
        batch_size = y_init.shape[0]
        dt = 1.0 / self.si_steps
        y = y_init
        for step in range(1, self.si_steps + 1):
            t = torch.full((batch_size,), step / self.si_steps, device=y.device)
            t -= 0.5 / self.si_steps
            y = y + dt * self.drift(y, t, cond)
        return y
