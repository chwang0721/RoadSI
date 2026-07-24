"""Denoising diffusion training and DDIM sampling for reference trajectories."""

import torch
import torch.nn.functional as F


def extract(input, t, x):
    """Gather one schedule value per sample and broadcast it over ``x``."""
    out = torch.gather(input, dim=0, index=t)
    reshape = [t.shape[0]] + [1] * (len(x.shape) - 1)
    return out.reshape(*reshape)


def make_beta_schedule(schedule, steps, start, end):
    """Create a beta noise schedule with ``steps`` diffusion levels."""
    if schedule == "linear":
        betas = torch.linspace(start, end, steps)
    elif schedule == "quad":
        betas = torch.linspace(start ** 0.5, end ** 0.5, steps) ** 2
    elif schedule == "sigmoid":
        betas = torch.linspace(-6, 6, steps)
        betas = torch.sigmoid(betas) * (end - start) + start
    return betas


class DDIM:
    """Train a noise predictor and sample trajectories with DDIM updates."""

    def __init__(self, sampling_steps, device):
        self.device = device
        self.sampling_steps = sampling_steps

    def diffusion_config(self, steps):
        """Precompute the forward-diffusion coefficients on the target device."""
        betas = make_beta_schedule(schedule="linear", steps=steps, start=0.0001, end=0.04)
        alphas = (1 - betas).to(self.device)
        alphas_prod = torch.cumprod(alphas, dim=0)
        alphas_bar_sqrt = torch.sqrt(alphas_prod)
        one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)
        return alphas, alphas_bar_sqrt, one_minus_alphas_bar_sqrt

    def noise_estimation_loss(self, model, x_0, steps, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, sd):
        """Return MSE between sampled Gaussian noise and model prediction.

        ``x_0`` has shape ``[batch, length, 2]`` and ``sd`` contains the
        normalized start/end coordinates used for conditioning.
        """
        batch_size = x_0.shape[0]
        # Pair each sampled timestep with its mirrored timestep to reduce
        # minibatch variance while retaining a uniform marginal distribution.
        t = torch.randint(low=0, high=steps, size=(batch_size // 2 + 1,), device=self.device)
        t = torch.cat([t, steps - t - 1], dim=0)[:batch_size]

        mean = extract(alphas_bar_sqrt, t, x_0) * x_0
        var_sqrt = extract(one_minus_alphas_bar_sqrt, t, x_0)
        e = torch.randn_like(x_0)
        x = mean + var_sqrt * e

        output = model(x, t, sd)
        loss = F.mse_loss(output, e)
        return loss

    def compute_alpha(self, beta, t):
        """Return cumulative alpha values for a batch of diffusion indices."""
        beta = torch.cat([torch.zeros(1, device=self.device), beta], dim=0)
        a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1)
        return a

    def p_xt(self, xt, noise, t, next_t, beta, eta=0):
        """Advance one reverse DDIM step from ``t`` to ``next_t``."""
        at = self.compute_alpha(beta, t)
        at_next = self.compute_alpha(beta, next_t)
        x0_t = (xt - noise * (1 - at).sqrt()) / at.sqrt()
        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
        c2 = ((1 - at_next) - c1 ** 2).sqrt()
        eps = torch.randn(xt.shape, device=self.device)
        xt_next = at_next.sqrt() * x0_t + c1 * eps + c2 * noise
        return xt_next

    def reverse_process(self, model, shape, steps, beta, sd, init_noise=None):
        """Generate a trajectory batch by traversing a strided reverse schedule."""
        skip = steps // self.sampling_steps
        seq = range(0, steps, skip)
        seq_next = [-1] + list(seq[:-1])
        x = torch.randn(shape, device=self.device) if init_noise is None else init_noise.to(self.device)
        n = x.shape[0]
        outputs = []

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n, device=self.device) * i).long()
            next_t = (torch.ones(n, device=self.device) * j).long()
            with torch.no_grad():
                pred_noise = model(x, t, sd)
                x = self.p_xt(x, pred_noise, t, next_t, beta)
                outputs.append(x)
        return outputs[-1]
