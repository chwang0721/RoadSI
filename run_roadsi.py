"""Train and evaluate RoadSI's factorized spatial and temporal refiners."""

import argparse
import math
import os

import torch
import torch.distributed as dist
import torch.optim as optim
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from models.DDIM import DDIM
from models.Road_StochasticInterpolant import RoadStochasticInterpolant
from models.Time_StochasticInterpolant import TimeStochasticInterpolant
from road_network_utils import prepare_road_constraint
from settings import gather_trajs, get_logger, set_seed, setup_environment
from utils import (
    dataloader_roadsi_ddp,
    ddp_average,
    evaluation,
    load_ref_model,
    neutral_time_value,
    prepare_evaluation_reference,
    roadsi_checkpoint_path,
    roadsi_log_path,
    road_radii,
    sample_reference,
    LOG_PACE_CLAMP,
    MIN_REL_INTERVAL,
    MIN_SEGMENT_DISTANCE_KM,
    segment_distances_km_torch,
    time_condition_features,
)


def selection_score(metrics):
    """Combine spatial fidelity and relative travel-time JSD for selection."""
    rel_time = metrics["rel_travel_time_jsd"]
    if not math.isfinite(rel_time):
        return float("-inf")
    return float(metrics["pattern_score"] - 100 * rel_time)


def save_checkpoint(model_path, spatial_model, time_model):
    """Save both DDP-wrapped model states in one RoadSI checkpoint."""
    torch.save({"spatial_model": spatial_model.module.state_dict(),
                "time_model": time_model.module.state_dict()}, model_path)


def build_spatial_model(device, dataset, configs, mean_tensor, std_tensor):
    """Build the road-aware spatial interpolant and wrap it with DDP."""
    road_nodes, node2edge, road_edges = prepare_road_constraint(dataset)
    # R0 and R1 measure typical reference/real distances from the road network.
    r0, r1 = road_radii(dataset, mean_tensor, std_tensor, road_nodes, node2edge, road_edges, k=configs["model"]["k"])
    model = RoadStochasticInterpolant(
        configs["diffusion"]["si_steps"], configs["model"]["space_lambda_gamma"], configs["model"]["lambda_rho"],
        configs["model"]["k"], configs["model"]["channel_size"], mean_tensor, std_tensor,
        road_nodes, node2edge, road_edges, r0, r1, configs["model"]["search_mode"],
    ).to(device)
    return DDP(model, device_ids=[device.index], output_device=device.index)


def build_time_model(device, configs, cond_dim):
    """Build the route-conditioned temporal interpolant and wrap it with DDP."""
    model = TimeStochasticInterpolant(
        configs["diffusion"]["si_steps"], configs["model"]["time_lambda_gamma"],
        configs["model"]["channel_size"], cond_dim, configs["model"]["time_residual_num"],
    ).to(device)
    return DDP(model, device_ids=[device.index], output_device=device.index)


def generate_eval_space(spatial_model, ref_model, ddim, evalData, mean_tensor, std_tensor, alphas, steps, device):
    """Sample reference paths and refine one validation/test split on one rank."""
    spatial_model.eval()
    local_gen_space = []
    with torch.inference_mode():
        for trajs in evalData:
            trajs = (trajs.to(device, non_blocking=True) - mean_tensor) / std_tensor
            ref_trajs = sample_reference(ref_model, ddim, trajs, steps, alphas)
            gen_space = spatial_model.module.ode_ve_road(ref_trajs) * std_tensor + mean_tensor
            local_gen_space.append(gen_space)
    return torch.cat(local_gen_space, dim=0)


def time_value_to_delta_t(spatial_trajs, time_value):
    """Convert per-point log pace to positive segment durations in seconds."""
    segment_dist = segment_distances_km_torch(spatial_trajs).clamp_min(MIN_SEGMENT_DISTANCE_KM)
    log_pace = time_value[:, 1:, 0].clamp(-LOG_PACE_CLAMP, LOG_PACE_CLAMP)
    return (segment_dist * torch.exp(log_pace)).clamp_min(MIN_REL_INTERVAL)


def delta_t_to_time_value(spatial_trajs, delta_t):
    """Convert segment durations to the model's per-point log-pace layout."""
    time_value = torch.zeros((*spatial_trajs.shape[:-1], 1), dtype=spatial_trajs.dtype, device=spatial_trajs.device)
    segment_dist = segment_distances_km_torch(spatial_trajs).clamp_min(MIN_SEGMENT_DISTANCE_KM)
    log_pace = torch.log(delta_t.clamp_min(MIN_REL_INTERVAL) / segment_dist)
    log_pace = torch.nan_to_num(log_pace, nan=0.0, posinf=LOG_PACE_CLAMP, neginf=-LOG_PACE_CLAMP)
    time_value[:, 1:, 0] = log_pace.clamp(-LOG_PACE_CLAMP, LOG_PACE_CLAMP)
    return time_value


def constrain_total_duration(spatial_trajs, time_value, prior_time_value):
    """Rescale predicted intervals to preserve the sampled prior duration."""
    pred_delta_t = time_value_to_delta_t(spatial_trajs, time_value)
    prior_delta_t = time_value_to_delta_t(spatial_trajs, prior_time_value)
    pred_total = pred_delta_t.sum(dim=1, keepdim=True).clamp_min(MIN_REL_INTERVAL)
    target_total = prior_delta_t.sum(dim=1, keepdim=True).clamp_min(MIN_REL_INTERVAL)
    return delta_t_to_time_value(spatial_trajs, pred_delta_t * (target_total / pred_total))


def normalized_time_inputs(spatial_trajs, time_stats, time_prior, return_raw_y0=False):
    """Build normalized route conditions and a neutral temporal prior.

    Conditions have shape ``[B, L, 3]``; the prior state has shape
    ``[B, L, 1]`` and stores log pace from the second position onward.
    """
    cond = time_condition_features(spatial_trajs)
    cond = (cond - time_stats["cond_mean"].view(1, 1, -1)) / time_stats["cond_std"].view(1, 1, -1)
    raw_y0 = neutral_time_value(spatial_trajs, time_prior)
    y0 = (raw_y0 - time_stats["value_mean"].view(1, 1, 1)) / time_stats["value_std"].view(1, 1, 1)
    if return_raw_y0:
        return cond, y0, raw_y0
    return cond, y0


def generate_temporal_batch(time_model, spatial_trajs, time_stats, time_prior):
    """Refine one spatial batch with time values and return ``[B, L, 3]``."""
    cond, y0, raw_y0 = normalized_time_inputs(spatial_trajs, time_stats, time_prior, return_raw_y0=True)
    y = time_model.module.ode(y0, cond)
    time_value = y * time_stats["value_std"].view(1, 1, 1) + time_stats["value_mean"].view(1, 1, 1)
    # Retain the prior's plausible trip duration while refining local rhythm.
    time_value = constrain_total_duration(spatial_trajs, time_value, raw_y0)
    return torch.cat((spatial_trajs, time_value), dim=-1)


def generate_temporal_trajs(time_model, spatial_trajs, time_stats, time_prior, batch_size):
    """Generate temporal channels for rank-local paths in bounded batches."""
    time_model.eval()
    local_gen_trajs = []
    with torch.inference_mode():
        for start in range(0, spatial_trajs.shape[0], batch_size):
            spatial_batch = spatial_trajs[start:start + batch_size]
            local_gen_trajs.append(generate_temporal_batch(time_model, spatial_batch, time_stats, time_prior))
    return torch.cat(local_gen_trajs, dim=0)


def evaluate_roadsi(spatial_model, time_model, ref_model, ddim, evalData, eval_trajs,
                    mean_tensor, std_tensor, time_stats, time_prior, alphas, steps,
                    device, dataset, logger, real_eval_stats=None):
    """Run the factorized generator and compute metrics on rank 0."""
    local_eval_space = generate_eval_space(
        spatial_model, ref_model, ddim, evalData, mean_tensor, std_tensor, alphas, steps, device
    )
    local_gen_trajs = generate_temporal_trajs(
        time_model, local_eval_space, time_stats, time_prior, evalData.batch_size
    )
    all_gen_trajs = gather_trajs(local_gen_trajs)

    if dist.get_rank() != 0:
        return None

    # Remove DistributedSampler padding before comparing with the full split.
    all_gen_trajs = all_gen_trajs[:len(eval_trajs)]
    real_trajs = eval_trajs.numpy()
    return evaluation(all_gen_trajs, real_trajs, dataset, logger, real_eval_stats)


def train(spatial_model, time_model, ref_model, ddim, trainData, valData, val_trajs,
          mean_tensor, std_tensor, time_stats, time_prior, alphas, steps,
          device, logger, model_path, dataset, lr, epochs):
    """Train the spatial and temporal interpolants with separate optimizers."""
    optimizer_space = optim.AdamW(spatial_model.parameters(), lr=lr)
    optimizer_time = optim.AdamW(time_model.parameters(), lr=lr)
    scheduler_space = optim.lr_scheduler.StepLR(optimizer_space, step_size=500, gamma=0.9)
    scheduler_time = optim.lr_scheduler.StepLR(optimizer_time, step_size=500, gamma=0.9)
    rank = dist.get_rank()
    last_score = float("-inf")
    saved_checkpoint = False
    real_eval_stats = (
        prepare_evaluation_reference(val_trajs.numpy(), dataset)
        if rank == 0 else None
    )

    for epoch in range(epochs):
        trainData.sampler.set_epoch(epoch)
        spatial_model.train()
        time_model.train()
        space_loss_total = 0.0
        time_loss_total = 0.0

        for real_space, ref_space, target_time in trainData:
            # Spatial refinement learns the rematched reference-to-real bridge.
            real_space_raw = real_space.to(device, non_blocking=True)
            real_space = (real_space_raw - mean_tensor) / std_tensor
            ref_space = (ref_space.to(device, non_blocking=True) - mean_tensor) / std_tensor
            loss_space = spatial_model(ref_space, real_space)[0]
            optimizer_space.zero_grad(set_to_none=True)
            loss_space.backward()
            optimizer_space.step()

            # Temporal refinement is trained on real route geometry and log pace.
            cond, y0 = normalized_time_inputs(real_space_raw.detach(), time_stats, time_prior)
            y1 = target_time.to(device, non_blocking=True)
            loss_time = time_model(cond, y0, y1)[0]
            optimizer_time.zero_grad(set_to_none=True)
            loss_time.backward()
            optimizer_time.step()

            space_loss_total += loss_space.item()
            time_loss_total += loss_time.item()

        scheduler_space.step()
        scheduler_time.step()
        num_batches = len(trainData)
        space_loss_total = ddp_average(space_loss_total, num_batches, device)
        time_loss_total = ddp_average(time_loss_total, num_batches, device)

        if (epoch + 1) % 10 == 0 and rank == 0:
            logger.info(f"Epoch {epoch + 1}, SpaceLoss: {space_loss_total:.5f}, TimeLoss: {time_loss_total:.5f}")

        if (epoch + 1) % 100 == 0:
            metrics = evaluate_roadsi(
                spatial_model, time_model, ref_model, ddim, valData, val_trajs,
                mean_tensor, std_tensor, time_stats, time_prior, alphas, steps,
                device, dataset, logger, real_eval_stats,
            )
            if rank == 0:
                score = selection_score(metrics)
                if score > last_score:
                    last_score = score
                    save_checkpoint(model_path, spatial_model, time_model)
                    saved_checkpoint = True
            dist.barrier()

    if rank == 0 and not saved_checkpoint:
        save_checkpoint(model_path, spatial_model, time_model)


def test(spatial_model, time_model, ref_model, ddim, testData, test_trajs,
         mean_tensor, std_tensor, time_stats, time_prior, alphas, steps,
         device, logger, model_path, dataset):
    """Restore a RoadSI checkpoint and evaluate the full factorized pipeline."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    spatial_model.module.load_state_dict(checkpoint["spatial_model"])
    time_model.module.load_state_dict(checkpoint["time_model"])
    evaluate_roadsi(
        spatial_model, time_model, ref_model, ddim, testData, test_trajs,
        mean_tensor, std_tensor, time_stats, time_prior, alphas, steps,
        device, dataset, logger,
    )


def main():
    """Configure DDP, data, models, and the selected RoadSI run mode."""
    set_seed(123)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--dataset", type=str, default="sz", choices=["sz", "porto", "cd"])
    args = parser.parse_args()

    # ``torchrun`` exposes the process-to-GPU mapping through LOCAL_RANK.
    local_rank = int(os.environ["LOCAL_RANK"])
    device = setup_environment(local_rank)
    configs = yaml.safe_load(open(f"configs/roadsi_{args.dataset}.yaml", "r", encoding="utf-8"))
    # Configuration batch size is global across all local ranks.
    device_num = torch.cuda.device_count()
    batch_size = configs["train"]["batch_size"] // device_num

    trainData, evalData, mean_tensor, std_tensor, time_stats, eval_trajs, time_prior = dataloader_roadsi_ddp(
        batch_size, device, args.dataset, args.mode
    )

    spatial_model = build_spatial_model(device, args.dataset, configs, mean_tensor, std_tensor)
    time_model = build_time_model(device, configs, int(time_stats["cond_mean"].numel()))
    ref_model = load_ref_model(device, args.dataset, configs["model"]["channel_size"])
    ddim = DDIM(configs["diffusion"]["ref_sampling_steps"], device)
    alphas, _, _ = ddim.diffusion_config(configs["diffusion"]["ref_train_steps"])

    log_path = roadsi_log_path(args.dataset)
    model_path = roadsi_checkpoint_path(args.dataset)

    logger = None
    if local_rank == 0:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        logger = get_logger(log_path)
        if args.mode == "train":
            logger.info("RoadSI starts training!")
        elif args.mode == "test":
            logger.info("RoadSI starts testing!")

    if args.mode == "train":
        train(
            spatial_model, time_model, ref_model, ddim, trainData, evalData, eval_trajs,
            mean_tensor, std_tensor, time_stats, time_prior,
            alphas, configs["diffusion"]["ref_train_steps"],
            device, logger, model_path, args.dataset,
            configs["train"]["lr"], configs["train"]["epochs"],
        )
    elif args.mode == "test":
        test(
            spatial_model, time_model, ref_model, ddim, evalData, eval_trajs,
            mean_tensor, std_tensor, time_stats, time_prior,
            alphas, configs["diffusion"]["ref_train_steps"], device, logger,
            model_path, args.dataset,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
