"""Road-aware stochastic interpolant for refining spatial trajectories."""

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import KDTree
from torch_cluster import knn

from models.VENets import ENet, VNet


class RoadStochasticInterpolant(nn.Module):
    """Transport reference paths toward real paths under a road-aware score.

    Spatial trajectories use normalized ``[batch, length, 2]`` latitude/
    longitude tensors. Road geometry is stored in both geographic and normalized
    coordinates so neighbor lookup and model updates use the appropriate space.
    """

    def __init__(
        self,
        si_steps: int,
        lambda_gamma: float,
        lambda_rho: float,
        k: int,
        channel_size: int,
        mean_tensor: torch.Tensor,
        std_tensor: torch.Tensor,
        road_nodes: np.ndarray,
        node2edge: np.ndarray,
        road_edges: np.ndarray,
        R0: float,
        R1: float,
        search_mode: str,
    ):
        super().__init__()

        self.si_steps = si_steps
        self.lambda_gamma = lambda_gamma
        self.lambda_rho = lambda_rho
        self.k = k
        self.search_mode = search_mode

        self.gamma_power = 0.5
        self.lambda_power = 1.0
        self.road_alpha = 0.1

        self.mean_tensor = mean_tensor.view(1, 2)
        self.std_tensor = std_tensor.view(1, 2)
        self.spatial_mean = self.mean_tensor
        self.spatial_std = self.std_tensor
        self.device = mean_tensor.device

        # Segment projection is performed in the same normalized space as xt.
        road_edges_t = torch.from_numpy(road_edges).float().to(self.device)
        self.road_edges_norm = (road_edges_t - self.spatial_mean) / self.spatial_std

        self.node2edge = torch.from_numpy(node2edge).long().to(self.device)
        self.road_nodes = torch.from_numpy(road_nodes).float().to(self.device)

        self.VNet = VNet(channel_size)  # Velocity v(x, t, r(x)).
        self.ENet = ENet(channel_size)  # Noise estimate eta(x, t).

        self.R0 = R0
        self.R1 = R1

        if self.search_mode == "kdtree":
            # SciPy lookup runs on CPU; ``knn`` mode keeps the search on GPU.
            self.edge_kdtree = KDTree(road_nodes)

    def gamma_t(self, t: torch.Tensor):
        """Return the stochastic bridge's noise scale at time ``t``."""
        base = t * (1 - t)
        return (self.lambda_gamma * (base ** self.gamma_power)).reshape(-1, 1, 1)

    def g_g_der(self, t: torch.Tensor):
        """Return the derivative of half the squared noise scale."""
        f = self.gamma_power
        base = t * (1 - t)
        base_prime = 1 - 2 * t
        return ((self.lambda_gamma ** 2) * f * (base ** (2 * f - 1)) * base_prime).reshape(-1, 1, 1)

    def rho_t(self, t: torch.Tensor) -> torch.Tensor:
        t = t.clamp(0.0, 1.0)
        gate = torch.relu(2.0 * t - 1.0)
        return (self.lambda_rho * t.pow(self.lambda_power) * gate).reshape(-1, 1, 1)

    def compute_road_proj(self, xt: torch.Tensor, eps: float = 1e-6):
        """Project every trajectory point onto its locally dominant road edge.

        Neighboring dense road nodes vote for an edge ID; each query point is
        then projected onto the winning segment. The result is ``[B, L, 2]``.
        """
        B, L, _ = xt.shape
        x_space = xt[:, :, :2]
        x_flat = x_space.reshape(-1, 2)
        x_query = x_flat * self.spatial_std + self.spatial_mean

        if self.search_mode == "kdtree":
            x_query = x_query.detach().cpu().numpy()
            _, idxs = self.edge_kdtree.query(x_query, k=self.k)
            if self.k == 1:
                idxs = idxs[:, None]
            idxs = torch.from_numpy(idxs).long().to(self.device)

        elif self.search_mode == "knn":
            idxs = knn(self.road_nodes, x_query, k=self.k)[1].view(-1, self.k)

        # Dense-node neighbors vote for the most representative source edge.
        edges_idxs = self.node2edge[idxs]
        edges_mode = torch.mode(edges_idxs, dim=1)[0]
        edges = self.road_edges_norm[edges_mode]
        l1, l2 = edges[:, 0, :], edges[:, 1, :]
        v = l2 - l1
        vv = (v * v).sum(-1, keepdim=True).clamp_min(eps)
        # Clamp the line parameter so the projection remains on the segment.
        u = (((x_flat - l1) * v).sum(-1, keepdim=True) / vv).clamp(0.0, 1.0)
        proj = l1 + u * v
        r_xt = proj.view(B, L, 2)

        return r_xt

    def R_t(self, t: torch.Tensor):
        """Linearly interpolate the road-distance radius from reference to data."""
        t_ = t.view(-1, 1, 1)
        return t_ * self.R1 + (1.0 - t_) * self.R0

    def road_score(self, x: torch.Tensor, r_xt: torch.Tensor, t: torch.Tensor, eps: float = 1e-6):
        """Compute a smooth unit-vector score that attracts points to roads."""
        diff = x[:, :, :2] - r_xt
        d = torch.norm(diff, dim=-1, keepdim=True)
        n = diff / d.clamp_min(eps)
        R_now = self.R_t(t)
        tau = (self.road_alpha * R_now).clamp_min(eps)
        # The sigmoid activates attraction mainly outside the expected radius.
        sig = torch.sigmoid((d - R_now) / tau)
        s_road = torch.zeros_like(x)
        s_road[:, :, :2] = -sig * n
        return s_road

    def build_xt(self, t_: torch.Tensor, gamma_t: torch.Tensor, z: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor):
        """Sample an intermediate state along the noisy linear bridge."""
        return (1.0 - t_) * x0 + t_ * x1 + gamma_t * z

    def loss_ve(self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor):
        """Compute velocity and noise regression objectives at sampled times."""
        B = x0.shape[0]
        t_ = t.view(B, 1, 1)
        gamma_t = self.gamma_t(t)

        z = torch.randn_like(x0)
        xt = self.build_xt(t_, gamma_t, z, x0, x1)

        r_xt = self.compute_road_proj(xt)

        vt = self.VNet(xt, t, r_xt)
        et = self.ENet(xt, t)
        dtIt = x1 - x0

        loss_v_dim = 0.5 * vt ** 2 - dtIt * vt
        loss_e_dim = 0.5 * et ** 2 - z * et

        loss_v = torch.sum(loss_v_dim, dim=-1).mean()
        loss_e = torch.sum(loss_e_dim, dim=-1).mean()
        return loss_v, loss_e

    def total_loss_road(self, x0: torch.Tensor, x1: torch.Tensor, lambda_e: float = 1.0):
        """Sample bridge times and return total, velocity, and noise losses."""
        B = x0.shape[0]
        # Use interval midpoints to avoid the gamma singularity at the endpoints.
        t = torch.randint(1, self.si_steps + 1, (B,), device=self.device).float() / self.si_steps
        t -= 0.5 / self.si_steps

        loss_v, loss_e = self.loss_ve(t, x0, x1)
        total = loss_v + lambda_e * loss_e
        return total, loss_v, loss_e

    def forward(self, x0: torch.Tensor, x1: torch.Tensor, lambda_e: float = 1.0):
        """Evaluate the training objective for paired reference and real paths."""
        return self.total_loss_road(x0, x1, lambda_e)

    def drift(self, xt: torch.Tensor, t: torch.Tensor, eps: float = 1e-6):
        """Combine learned data and road scores into the probability-flow drift."""
        r_xt = self.compute_road_proj(xt)
        vt = self.VNet(xt, t, r_xt)
        et = self.ENet(xt, t)

        gamma_t = self.gamma_t(t)
        s_data = -et / (gamma_t + eps)

        s_road = self.road_score(xt, r_xt, t)
        s_comb = s_data + self.rho_t(t) * s_road
        return vt - self.g_g_der(t) * s_comb

    def ode_ve_road(self, x_init: torch.Tensor):
        """Refine reference trajectories with explicit Euler ODE integration."""
        B, *x_shape = x_init.shape
        dt = 1.0 / self.si_steps

        xt = x_init
        for step in range(1, self.si_steps + 1):
            t_val = step / self.si_steps
            t = torch.full((B,), t_val, device=self.device)
            t -= 0.5 / self.si_steps
            update = dt * self.drift(xt, t)
            xt = xt + update
        return xt
