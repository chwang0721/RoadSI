"""Data, geometry, temporal-prior, distributed, and evaluation utilities."""

from math import asin, cos, radians, sin, sqrt

import numpy as np
import scipy
import torch
import torch.distributed as dist
from scipy.spatial import KDTree
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from models.ReferenceNet import RefModel


# Numerical guards shared by temporal conversions and metric calculations.
MIN_REL_INTERVAL = 1e-6
MIN_SEGMENT_DISTANCE_KM = 1e-6
LOG_PACE_CLAMP = 20.0

# Input datasets and generated intermediate artifacts currently share one root.
DATA_ROOT = "./data"
ARTIFACT_ROOT = "./data"


def relative_seconds_to_delta_t(trajs):
    """Replace cumulative relative timestamps with consecutive intervals."""
    delta_t = trajs[:, 1:, 2] - trajs[:, :-1, 2]
    out = trajs.clone()
    out[:, 0, 2] = 0.0
    out[:, 1:, 2] = delta_t
    return out


def delta_t_to_log_pace(trajs):
    """Convert segment intervals to log(seconds per kilometer).

    The first temporal value is a zero sentinel because the first point has no
    incoming segment.
    """
    segment_dist = segment_distances_km_torch(trajs[:, :, :2]).clamp_min(MIN_SEGMENT_DISTANCE_KM)
    delta_t = trajs[:, 1:, 2].clamp_min(MIN_REL_INTERVAL)
    log_pace = torch.log(delta_t / segment_dist)
    log_pace = torch.nan_to_num(log_pace, nan=0.0, posinf=LOG_PACE_CLAMP, neginf=-LOG_PACE_CLAMP)

    out = trajs.clone()
    out[:, 0, 2] = 0.0
    out[:, 1:, 2] = log_pace.clamp(-LOG_PACE_CLAMP, LOG_PACE_CLAMP)
    return out


def relative_seconds_to_log_pace(trajs):
    """Convert cumulative relative timestamps directly to model log pace."""
    return delta_t_to_log_pace(relative_seconds_to_delta_t(trajs))


def log_pace_to_delta_t(trajs):
    """Convert NumPy trajectory log pace back to positive segment intervals."""
    trajs = np.asarray(trajs, dtype=np.float32)
    out = trajs.copy()
    out[:, 0, 2] = 0.0
    segment_dist = np.clip(segment_distances_km(out[:, :, :2]), MIN_SEGMENT_DISTANCE_KM, None)
    log_pace = np.clip(trajs[:, 1:, 2], -LOG_PACE_CLAMP, LOG_PACE_CLAMP)
    delta_t = segment_dist * np.exp(log_pace)
    out[:, 1:, 2] = np.clip(delta_t, MIN_REL_INTERVAL, None)
    return out


def log_pace_to_relative_seconds(trajs):
    """Convert log pace to cumulative seconds relative to trajectory start."""
    delta_t_trajs = log_pace_to_delta_t(trajs)
    out = delta_t_trajs.copy()
    out[:, 0, 2] = 0.0
    out[:, 1:, 2] = np.cumsum(delta_t_trajs[:, 1:, 2], axis=1)
    return out


def dataset_dir(dataset):
    """Return the input directory for ``dataset``."""
    return f"{DATA_ROOT}/{dataset}"


def artifact_dir(dataset):
    """Return the intermediate-artifact directory for ``dataset``."""
    return f"{ARTIFACT_ROOT}/{dataset}"


def artifact_path(dataset, stem):
    """Return a dataset artifact path with a NumPy extension."""
    return f"{artifact_dir(dataset)}/{stem}.npy"


def ref_checkpoint_path(dataset):
    """Return the reference-model checkpoint path for a dataset."""
    return f"./checkpoints/{dataset}/ref.pth"


def roadsi_checkpoint_path(dataset):
    """Return the joint RoadSI checkpoint path for a dataset."""
    return f"./checkpoints/{dataset}/roadsi.pth"


def roadsi_log_path(dataset):
    """Return the RoadSI training/evaluation log path for a dataset."""
    return f"./logs/{dataset}/roadsi.log"


def spatial_condition(trajs):
    """Concatenate start and end coordinates into ``[batch, 4]`` conditions."""
    return torch.cat((trajs[:, 0, :2], trajs[:, -1, :2]), dim=1)


def ddp_average(total, count, device):
    """Compute a count-weighted scalar average across all distributed ranks."""
    stat = torch.tensor([float(total), float(count)], device=device)
    dist.all_reduce(stat, op=dist.ReduceOp.SUM)
    return (stat[0] / stat[1].clamp_min(1.0)).item()


def road_projection(normalized_trajs, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=5, eps=1e-6):
    """Project normalized trajectory points onto locally selected road segments.

    The ``k`` nearest dense road nodes vote for an original edge, after which
    each point is projected onto that edge in normalized coordinate space.
    """
    B, L, _ = normalized_trajs.shape
    x_flat = normalized_trajs[:, :, :2].reshape(-1, 2).cpu()
    mean_tensor = mean_tensor.detach().cpu().view(1, 2)
    std_tensor = std_tensor.detach().cpu().view(1, 2)

    node2edge_t = torch.from_numpy(node2edge).long()
    road_edges_t = torch.from_numpy(road_edges).float()
    road_edges_norm = (road_edges_t - mean_tensor) / std_tensor

    query_points = (x_flat * std_tensor + mean_tensor).numpy()
    _, idxs = KDTree(road_nodes).query(query_points, k=k)
    if k == 1:
        idxs = idxs[:, None]
    idxs = torch.from_numpy(np.asarray(idxs)).long()

    # Resolve noisy node-level neighbors with a majority vote over edge IDs.
    edge_ids = node2edge_t[idxs]
    edge_mode = torch.mode(edge_ids, dim=1)[0]
    edges = road_edges_norm[edge_mode]
    l1, l2 = edges[:, 0, :], edges[:, 1, :]
    v = l2 - l1
    vv = (v * v).sum(-1, keepdim=True).clamp_min(eps)
    u = (((x_flat - l1) * v).sum(-1, keepdim=True) / vv).clamp(0.0, 1.0)
    return (l1 + u * v).view(B, L, 2)


def mean_road_distance(normalized_trajs, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=5):
    """Return mean normalized distance between trajectories and road projections."""
    projection = road_projection(normalized_trajs, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=k)
    distance = torch.norm(normalized_trajs[:, :, :2].cpu() - projection, dim=-1)
    return float(distance.mean())


def road_radii(dataset, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=5):
    """Estimate reference and real road-distance radii from matched pairs."""
    train_pairs = torch.from_numpy(np.load(artifact_path(dataset, "matched_traj_pairs"))).float()
    real_trajs, ref_trajs = train_pairs[:, 0, :, :2], train_pairs[:, 1, :, :2]
    mean_cpu = mean_tensor.detach().cpu().view(1, 1, 2)
    std_cpu = std_tensor.detach().cpu().view(1, 1, 2)

    real_norm = (real_trajs - mean_cpu) / std_cpu
    ref_norm = (ref_trajs - mean_cpu) / std_cpu
    real_radius = mean_road_distance(real_norm, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=k)
    ref_radius = mean_road_distance(ref_norm, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=k)
    return ref_radius, real_radius


def load_ref_model(device, dataset, channel_size):
    """Restore the frozen DDP-wrapped reference diffusion network."""
    model = RefModel(channel_size).to(device)
    model = DDP(model, device_ids=[device.index], output_device=device.index)
    model.module.load_state_dict(torch.load(ref_checkpoint_path(dataset), map_location=device, weights_only=True))
    model.eval()
    return model


def sample_reference(ref_model, ddim, trajs, steps, alphas):
    """Sample endpoint-conditioned reference paths for normalized trajectories."""
    sd = spatial_condition(trajs)
    ref_shape = (trajs.shape[0], trajs.shape[1], 2)
    init_noise = torch.randn(ref_shape, device=trajs.device)
    return ddim.reverse_process(ref_model, ref_shape, steps, 1 - alphas, sd, init_noise=init_noise)


def segment_distances_km_torch(spatial_trajs):
    """Compute Haversine length for each segment of ``[B, L, 2]`` trajectories."""
    source = spatial_trajs[:, :-1, :]
    target = spatial_trajs[:, 1:, :]
    lon1 = torch.deg2rad(source[..., 1].double())
    lat1 = torch.deg2rad(source[..., 0].double())
    lon2 = torch.deg2rad(target[..., 1].double())
    lat2 = torch.deg2rad(target[..., 0].double())
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = torch.sin(dlat / 2.0) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2.0) ** 2
    dist = 2.0 * torch.asin(torch.sqrt(torch.clamp(a, 0.0, 1.0))) * 6371.0
    return dist.to(dtype=spatial_trajs.dtype)


def time_condition_features(spatial_trajs):
    """Build per-point route features for temporal refinement.

    The three channels are incoming segment distance, cumulative-distance ratio,
    and total route distance. Output shape is ``[batch, length, 3]``.
    """
    batch_size, seq_len, _ = spatial_trajs.shape
    segment_dist = segment_distances_km_torch(spatial_trajs).clamp_min(0.0)
    step_dist = torch.zeros(batch_size, seq_len, dtype=spatial_trajs.dtype, device=spatial_trajs.device)
    step_dist[:, 1:] = segment_dist

    cumulative = torch.zeros_like(step_dist)
    cumulative[:, 1:] = torch.cumsum(segment_dist, dim=1)
    total = cumulative[:, -1:].clamp_min(MIN_SEGMENT_DISTANCE_KM)
    cumulative_ratio = cumulative / total
    total_distance = total.expand(-1, seq_len)

    return torch.stack((step_dist, cumulative_ratio, total_distance), dim=-1)


def estimate_distance_bin_duration_prior(train_trajs, num_bins=8):
    """Estimate an empirical trip-duration prior stratified by route distance.

    Each quantile bin retains observed durations for stochastic sampling and a
    median fallback for bins without valid observations.
    """
    segment_dist = segment_distances_km_torch(train_trajs[:, :, :2])
    delta_t = train_trajs[:, 1:, 2]
    valid = torch.isfinite(segment_dist) & torch.isfinite(delta_t) & (delta_t > MIN_REL_INTERVAL)
    safe_dist = torch.where(valid, segment_dist, torch.zeros_like(segment_dist))
    safe_time = torch.where(valid, delta_t, torch.zeros_like(delta_t))
    traj_dist = safe_dist.sum(dim=1)
    traj_duration = safe_time.sum(dim=1).clamp_min(MIN_REL_INTERVAL)
    valid_traj = torch.isfinite(traj_dist) & torch.isfinite(traj_duration) & (traj_dist > 1e-8)

    valid_dist = traj_dist[valid_traj]
    valid_duration = traj_duration[valid_traj]
    global_duration = torch.median(valid_duration).clamp_min(MIN_REL_INTERVAL)
    quantiles = torch.linspace(0.0, 1.0, num_bins + 1, device=train_trajs.device, dtype=train_trajs.dtype)
    edges = torch.quantile(valid_dist, quantiles)

    # Preserve the empirical duration samples rather than fitting a parametric
    # distribution, which keeps the prior faithful to the training data.
    durations = []
    median_durations = []
    for idx in range(num_bins):
        if idx == num_bins - 1:
            mask = valid_traj & (traj_dist >= edges[idx]) & (traj_dist <= edges[idx + 1])
        else:
            mask = valid_traj & (traj_dist >= edges[idx]) & (traj_dist < edges[idx + 1])
        bin_duration = traj_duration[mask]
        bin_duration = bin_duration[torch.isfinite(bin_duration) & (bin_duration > MIN_REL_INTERVAL)]
        if bin_duration.numel():
            durations.append(bin_duration)
            median_durations.append(torch.median(bin_duration).clamp_min(MIN_REL_INTERVAL))
        else:
            durations.append(global_duration.view(1))
            median_durations.append(global_duration)

    return {"edges": edges, "durations": durations, "median_durations": torch.stack(median_durations),
            "global_duration": global_duration,}

def _select_distance_bin_duration(segment_dist, duration_prior):
    """Sample one empirical duration from the distance bin of each trajectory."""
    edges = duration_prior["edges"].to(device=segment_dist.device, dtype=segment_dist.dtype)
    durations = duration_prior["durations"]
    median_durations = duration_prior["median_durations"].to(device=segment_dist.device, dtype=segment_dist.dtype)
    traj_dist = segment_dist.sum(dim=1)
    bin_idx = torch.bucketize(traj_dist, edges[1:-1], right=False).clamp(0, len(durations) - 1)

    selected = torch.empty_like(traj_dist)
    for idx, bin_duration in enumerate(durations):
        mask = bin_idx == idx
        if not torch.any(mask):
            continue

        values = bin_duration.to(device=segment_dist.device, dtype=segment_dist.dtype)
        values = values[torch.isfinite(values) & (values > MIN_REL_INTERVAL)]
        if values.numel():
            draw_idx = torch.randint(values.numel(), (int(mask.sum().item()),), device=segment_dist.device)
            selected[mask] = values[draw_idx]
        else:
            selected[mask] = median_durations[idx]

    return selected.clamp_min(MIN_REL_INTERVAL)


def neutral_duration_uniform_log_pace(spatial_trajs, duration_prior):
    """Allocate a sampled trip duration uniformly across segments as log pace.

    Equal time per segment is converted to pace using each segment's distance,
    producing the neutral state consumed by the temporal interpolant.
    """
    batch_size, seq_len, _ = spatial_trajs.shape
    log_pace = torch.zeros((*spatial_trajs.shape[:-1], 1), dtype=spatial_trajs.dtype, device=spatial_trajs.device)
    segment_dist = segment_distances_km_torch(spatial_trajs).clamp_min(MIN_SEGMENT_DISTANCE_KM)
    duration = _select_distance_bin_duration(segment_dist, duration_prior)
    interval = (duration / float(seq_len - 1)).clamp_min(MIN_REL_INTERVAL)
    value = torch.log(interval.view(batch_size, 1) / segment_dist)
    value = torch.nan_to_num(value, nan=0.0, posinf=LOG_PACE_CLAMP, neginf=-LOG_PACE_CLAMP)
    log_pace[:, 1:, 0] = value.clamp(-LOG_PACE_CLAMP, LOG_PACE_CLAMP)
    return log_pace


def neutral_time_value(spatial_trajs, time_prior):
    """Build the current neutral temporal prior for spatial trajectories."""
    return neutral_duration_uniform_log_pace(spatial_trajs, time_prior)


def get_delta_t_traj_data(dataset, device):
    """Load training trajectories and convert their timestamps to intervals."""
    train_trajs = torch.from_numpy(np.load(f'{dataset_dir(dataset)}/train_trajs.npy')).float()
    train_trajs = relative_seconds_to_delta_t(train_trajs)
    return train_trajs.to(device)


def get_traj_data(dataset, device, use_time=False):
    """Load train/test trajectories and compute training normalization stats.

    With ``use_time=False`` only latitude/longitude are returned. With
    ``use_time=True`` the third channel is converted from relative seconds to
    log pace before statistics are computed.
    """
    train_trajs = torch.from_numpy(np.load(f'{dataset_dir(dataset)}/train_trajs.npy')).float()
    test_trajs = torch.from_numpy(np.load(f'{dataset_dir(dataset)}/test_trajs.npy')).float()
    if use_time:
        train_trajs = relative_seconds_to_log_pace(train_trajs)
        test_trajs = relative_seconds_to_log_pace(test_trajs)
    else:
        train_trajs = train_trajs[:, :, :2]
        test_trajs = test_trajs[:, :, :2]

    mean_tensor = torch.mean(train_trajs, dim=(0, 1)).to(device)
    std_tensor = torch.std(train_trajs, dim=(0, 1)).clamp_min(1e-6).to(device)
    return train_trajs, test_trajs, mean_tensor, std_tensor


def dataloader_ddp(batch_size, device, dataset, mode):
    """Build the distributed data loader used by the reference model."""
    train_trajs, test_trajs, mean_tensor, std_tensor = get_traj_data(dataset, device, False)
    trajectories = test_trajs if mode == "test" else train_trajs
    sampler = DistributedSampler(trajectories, shuffle=mode == "train")
    data_loader = DataLoader(trajectories, batch_size=batch_size, sampler=sampler)
    return data_loader, mean_tensor, std_tensor


def _spatial_key(traj):
    """Create a byte-exact key from one float32 spatial trajectory."""
    return np.ascontiguousarray(traj[:, :2], dtype=np.float32).tobytes()


def build_time_branch_pairs(spatial_pairs, train_time_trajs):
    """Recover temporal targets corresponding to rematched real spatial paths.

    Exact spatial byte keys preserve the relationship between the rematched
    spatial artifact and the original training trajectory's time channel.
    """
    spatial_pairs_np = spatial_pairs.detach().cpu().numpy().astype(np.float32)
    train_trajs_np = train_time_trajs.detach().cpu().numpy().astype(np.float32)

    temporal_by_space = {}
    for traj in train_trajs_np:
        temporal_by_space.setdefault(_spatial_key(traj), traj)

    real_space = spatial_pairs[:, 0]
    real_temporal = [temporal_by_space[_spatial_key(real)] for real in spatial_pairs_np[:, 0]]
    real_temporal = torch.from_numpy(np.stack(real_temporal)).to(dtype=spatial_pairs.dtype)
    target_time = real_temporal[:, :, 2:3]
    return real_space, target_time


def dataloader_roadsi_ddp(batch_size, device, dataset):
    """Build RoadSI loaders, spatial stats, temporal stats, and duration prior."""
    _, test_space, space_mean, space_std = get_traj_data(dataset, device, False)
    train_time, test_time, _, _ = get_traj_data(dataset, device, True)
    train_delta_t = get_delta_t_traj_data(dataset, device)
    time_prior_value = estimate_distance_bin_duration_prior(train_delta_t)

    spatial_pairs = torch.from_numpy(np.load(artifact_path(dataset, "matched_traj_pairs"))).float()

    real_space, target_time = build_time_branch_pairs(spatial_pairs, train_time)
    ref_space = spatial_pairs[:, 1]

    # Temporal features and targets are standardized with training-only stats.
    cond = time_condition_features(real_space)
    cond_mean = cond.mean(dim=(0, 1)).to(device)
    cond_std = cond.std(dim=(0, 1)).clamp_min(1e-6).to(device)
    value_mean = target_time.mean(dim=(0, 1)).to(device)
    value_std = target_time.std(dim=(0, 1)).clamp_min(1e-6).to(device)
    target_time = (target_time - value_mean.cpu()) / value_std.cpu()

    train_dataset = TensorDataset(real_space, ref_space, target_time)
    trainData = DataLoader(train_dataset, batch_size=batch_size, sampler=DistributedSampler(train_dataset, shuffle=True))

    test_sampler = DistributedSampler(test_space, shuffle=False)
    testData = DataLoader(test_space, batch_size=batch_size, sampler=test_sampler)

    time_stats = {"cond_mean": cond_mean, "cond_std": cond_std, "value_mean": value_mean, "value_std": value_std}
    return trainData, testData, space_mean, space_std, time_stats, test_time, time_prior_value


def geodistance(lon1, lat1, lon2, lat2):
    """Return scalar Haversine distance in kilometers."""
    lon1, lat1, lon2, lat2 = map(radians, [float(lon1), float(lat1), float(lon2), float(lat2)])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    distance = 2 * asin(sqrt(a)) * 6371
    return distance


def eval_density(trajs, dataset):
    """Count trajectory points in a dataset-specific 100-meter spatial grid."""
    trajs = np.asarray(trajs, dtype=np.float32)
    if dataset == 'sz':
        bounds = {'min_lat': 22.48, 'max_lat': 22.58, 'min_lon': 113.9, 'max_lon': 114.1}
    elif dataset == 'porto':
        bounds = {'min_lat': 41.14, 'max_lat': 41.186, 'min_lon': -8.69, 'max_lon': -8.55}
    elif dataset == 'cd':
        bounds = {'min_lat': 30.56, 'max_lat': 30.79, 'min_lon': 103.92, 'max_lon': 104.21}

    grid_size = 0.1
    lat_num = max(int(geodistance(bounds['min_lon'], bounds['min_lat'], bounds['min_lon'], bounds['max_lat']) // grid_size), 1)
    lon_num = max(int(geodistance(bounds['min_lon'], bounds['min_lat'], bounds['max_lon'], bounds['min_lat']) // grid_size), 1)

    grid_density = np.zeros(lat_num * lon_num)
    lat_dist = bounds['max_lat'] - bounds['min_lat']
    lon_dist = bounds['max_lon'] - bounds['min_lon']
    lat_size, lon_size = lat_dist / lat_num, lon_dist / lon_num

    lat = trajs[:, :, 0].reshape(-1)
    lon = trajs[:, :, 1].reshape(-1)
    valid = (lat > bounds['min_lat']) & (lat < bounds['max_lat']) & (lon > bounds['min_lon']) & (lon < bounds['max_lon'])
    grid_i = ((lat[valid] - bounds['min_lat']) / lat_size).astype(np.int64)
    grid_j = ((lon[valid] - bounds['min_lon']) / lon_size).astype(np.int64)
    grid_i = np.clip(grid_i, 0, lat_num - 1)
    grid_j = np.clip(grid_j, 0, lon_num - 1)
    np.add.at(grid_density, grid_i * lon_num + grid_j, 1)

    return grid_density


def JS_divergence(p, q):
    """Compute base-2 Jensen-Shannon divergence between discrete counts."""
    epsilon = 1e-10
    p = np.asarray(p) + epsilon
    q = np.asarray(q) + epsilon

    p = p / np.sum(p)
    q = q / np.sum(q)

    M = (p + q) / 2
    return 0.5 * scipy.stats.entropy(p, M, base=2) + 0.5 * scipy.stats.entropy(q, M, base=2)


def calculate_jsd(real, generated):
    """Estimate distributional JSD with shared data-dependent histogram bins."""
    real = np.asarray(real, dtype=np.float64).reshape(-1)
    generated = np.asarray(generated, dtype=np.float64).reshape(-1)
    if len(real) == 0 or len(generated) == 0:
        return float("nan")

    MIN = min(np.min(real), np.min(generated))
    MAX = max(np.max(real), np.max(generated))

    num_bins = max(int(np.log2(len(real) + len(generated))) + 1, 5)
    num_bins = min(num_bins, 50)

    if abs(MAX - MIN) < 1e-10:
        MAX = MIN + 1e-6

    bins = np.linspace(MIN - 1e-6, MAX + 1e-6, num=num_bins)
    pdf1, _ = np.histogram(real, bins=bins)
    pdf2, _ = np.histogram(generated, bins=bins)
    return JS_divergence(pdf1, pdf2)


def eval_distance(trajs):
    """Return per-trajectory and per-segment travel distances."""
    segment_distances = segment_distances_km(trajs)
    distances = np.sum(segment_distances, axis=1)
    step_distances = segment_distances.reshape(-1)
    return distances, step_distances


def eval_radius(trajs):
    """Return mean radius from each trajectory's coordinate centroid."""
    trajs = np.asarray(trajs, dtype=np.float32)
    center_lat = np.mean(trajs[:, :, 0], axis=1, keepdims=True)
    center_lon = np.mean(trajs[:, :, 1], axis=1, keepdims=True)
    distances = geodistance_np(center_lon, center_lat, trajs[:, :, 1], trajs[:, :, 0])
    return np.mean(distances, axis=1)


def eval_pattern(real_density, generated_density, k=100):
    """Compare overlap between the top-``k`` most visited spatial cells."""
    top_k_real = np.argsort(real_density)[::-1][:k]
    top_k_generated = np.argsort(generated_density)[::-1][:k]
    presicion = len(set(top_k_real) & set(top_k_generated)) / k
    recall = len(set(top_k_real) & set(top_k_generated)) / len(set(top_k_real) | set(top_k_generated))
    if presicion + recall == 0:
        score = 0
    else:
        score = 2 * presicion * recall / (presicion + recall)
    return score


def cosine_similarity(u, v):
    """Return cosine similarity, or zero if either vector has near-zero norm."""
    epsilon = 1e-10
    u_norm = np.linalg.norm(u)
    v_norm = np.linalg.norm(v)
    if u_norm < epsilon or v_norm < epsilon:
        return 0
    return np.dot(u, v) / (u_norm * v_norm)


def _finite_1d(values):
    """Flatten numeric values and discard NaN and infinite entries."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return values[np.isfinite(values)]


def safe_jsd(real, generated):
    """Compute histogram JSD after filtering invalid values."""
    real = _finite_1d(real)
    generated = _finite_1d(generated)
    if len(real) == 0 or len(generated) == 0:
        return float("nan")
    return calculate_jsd(real, generated)


def geodistance_np(lon1, lat1, lon2, lat2):
    """Vectorized Haversine distance in kilometers for NumPy arrays."""
    lon1 = np.radians(lon1.astype(np.float64))
    lat1 = np.radians(lat1.astype(np.float64))
    lon2 = np.radians(lon2.astype(np.float64))
    lat2 = np.radians(lat2.astype(np.float64))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))) * 6371.0


def segment_distances_km(spatial_trajs):
    """Compute NumPy Haversine lengths for consecutive trajectory points."""
    spatial_trajs = np.asarray(spatial_trajs, dtype=np.float32)
    source = spatial_trajs[:, :-1, :]
    target = spatial_trajs[:, 1:, :]
    return geodistance_np(source[..., 1], source[..., 0], target[..., 1], target[..., 0]).astype(np.float32)


def temporal_intervals(trajs):
    """Return raw and positive-clipped intervals from relative timestamps."""
    trajs = np.asarray(trajs, dtype=np.float32)
    intervals_raw = trajs[:, 1:, 2] - trajs[:, :-1, 2]
    pace = intervals_raw
    intervals = np.clip(intervals_raw, MIN_REL_INTERVAL, None)
    return pace, intervals


def spatial_metric_components(spatial_trajs, dataset):
    """Collect the spatial distributions consumed by final evaluation metrics."""
    distances, step_distances = eval_distance(spatial_trajs)
    radius = eval_radius(spatial_trajs)
    density = eval_density(spatial_trajs, dataset)
    return {"distances": distances, "step_distances": step_distances, "radius": radius, "density": density}


def temporal_metric_components(trajs):
    """Collect interval, trip-time, and speed distributions for evaluation."""
    pace, intervals = temporal_intervals(trajs)
    segment_dist = segment_distances_km(trajs[:, :, :2])
    speed = segment_dist / intervals
    return {"pace": pace, "travel_time": np.sum(intervals, axis=1), "speed": speed}


def evaluation(gen_trajs, real_trajs, dataset, logger):
    """Evaluate generated trajectories and log spatial/temporal metrics.

    Inputs use ``[sample, length, 2]`` for spatial-only evaluation or
    ``[sample, length, 3]`` when the third channel contains model log pace.
    """
    gen_trajs = np.asarray(gen_trajs, dtype=np.float32)
    real_trajs = np.asarray(real_trajs, dtype=np.float32)
    temporal = gen_trajs.shape[-1] == 3
    gen_space = gen_trajs[:, :, :2]
    real_space = real_trajs[:, :, :2]
    real_stats = spatial_metric_components(real_space, dataset)
    gen_stats = spatial_metric_components(gen_space, dataset)

    distance_error = calculate_jsd(real_stats["distances"], gen_stats["distances"])
    step_distance_error = calculate_jsd(real_stats["step_distances"], gen_stats["step_distances"])
    radius_error = calculate_jsd(real_stats["radius"], gen_stats["radius"])
    density_similarity = cosine_similarity(real_stats["density"], gen_stats["density"])
    pattern_score = eval_pattern(real_stats["density"], gen_stats["density"])
    metrics = {
        "dist_jsd": distance_error,
        "step_dist_jsd": step_distance_error,
        "radius_jsd": radius_error,
        "density": density_similarity,
        "pattern_score": pattern_score,
        "pace_jsd": float("nan"),
        "rel_travel_time_jsd": float("nan"),
        "rel_speed_jsd": float("nan"),
    }

    logger.info('------------------------')
    logger.info(f"Dist-JSD: {'%.5f' % distance_error}")
    logger.info(f"StepDist-JSD: {'%.5f' % step_distance_error}")
    logger.info(f"Radius-JSD: {'%.5f' % radius_error}")
    logger.info(f"Density: {'%.5f' % density_similarity}")
    logger.info(f"Pattern: {'%.5f' % pattern_score}")
    if temporal:
        # Convert model log pace back to cumulative seconds before measuring
        # interval, trip-duration, and speed distributions.
        real_time_stats = temporal_metric_components(log_pace_to_relative_seconds(real_trajs))
        gen_time_trajs = log_pace_to_relative_seconds(gen_trajs)
        gen_time_stats = temporal_metric_components(gen_time_trajs)
        temporal_metrics = {
            "pace_jsd": safe_jsd(real_time_stats["pace"], gen_time_stats["pace"]),
            "rel_travel_time_jsd": safe_jsd(real_time_stats["travel_time"], gen_time_stats["travel_time"]),
            "rel_speed_jsd": safe_jsd(real_time_stats["speed"], gen_time_stats["speed"]),
        }
        logger.info(f"Pace-JSD: {'%.5f' % temporal_metrics['pace_jsd']}")
        logger.info(f"RelTravelTime-JSD: {'%.5f' % temporal_metrics['rel_travel_time_jsd']}")
        logger.info(f"RelSpeed-JSD: {'%.5f' % temporal_metrics['rel_speed_jsd']}")
        metrics.update(temporal_metrics)
    logger.info('------------------------')

    return metrics
