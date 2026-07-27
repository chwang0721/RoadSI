"""Train, evaluate, and sample the conditional reference diffusion model."""

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from models.DDIM import DDIM
from models.ReferenceNet import RefModel
from settings import create_directories, gather_trajs, get_logger, set_seed, setup_environment
from utils import (
    artifact_dir,
    artifact_path,
    dataloader_ddp,
    ddp_average,
    evaluation,
    prepare_evaluation_reference,
    ref_checkpoint_path,
    spatial_condition,
)


def checkpoint_selection_score(metrics):
    """Use the spatial pattern score to select the reference checkpoint."""
    return metrics["pattern_score"]


def train(model, ddim, trainData, valData, mean, std,
          alphas_bar_sqrt, one_minus_alphas_bar_sqrt, one_minus_alphas, steps,
          device, logger, model_path, dataset, lr, epochs):
    """Train the DDP-wrapped reference model with diffusion noise prediction."""

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.9)
    rank = dist.get_rank()
    last_score = float("-inf")
    saved_checkpoint = False
    if rank == 0:
        val_trajs_np = valData.dataset.numpy()
        real_eval_stats = prepare_evaluation_reference(val_trajs_np, dataset)

    for epoch in range(epochs):
        trainData.sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0

        for trajs in trainData:
            # Normalize spatial coordinates and condition on trajectory endpoints.
            trajs = (trajs.to(device, non_blocking=True) - mean) / std
            sd = spatial_condition(trajs)
            loss = ddim.noise_estimation_loss(model, trajs, steps, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, sd)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        epoch_loss = ddp_average(epoch_loss, len(trainData), device)

        if (epoch + 1) % 10 == 0 and rank == 0:
            logger.info(f"Epoch: {epoch + 1}, Loss: {epoch_loss:.5f}")

        if (epoch + 1) % 100 == 0:
            model.eval()
            local_gen_trajs = []
            with torch.inference_mode():
                for trajs in valData:
                    _, gen_trajs = sample_batch(
                        model, ddim, trajs, one_minus_alphas, steps, mean, std, device
                    )
                    local_gen_trajs.append(gen_trajs)

            all_gen_trajs = gather_trajs(torch.cat(local_gen_trajs, dim=0))
            if rank == 0:
                all_gen_trajs = all_gen_trajs[:len(val_trajs_np)]
                metrics = evaluation(
                    all_gen_trajs, val_trajs_np, dataset, logger, real_eval_stats
                )
                score = checkpoint_selection_score(metrics)
                if score > last_score:
                    last_score = score
                    torch.save(model.module.state_dict(), model_path)
                    saved_checkpoint = True

            dist.barrier()

    if rank == 0 and not saved_checkpoint:
        torch.save(model.module.state_dict(), model_path)


def sample_batch(model, ddim, trajs, one_minus_alphas, steps, mean, std, device):
    """Generate one spatial trajectory batch and restore geographic units."""
    real_trajs = trajs.to(device, non_blocking=True)
    normalized_trajs = (real_trajs - mean) / std
    sd = spatial_condition(normalized_trajs)
    gen_trajs_norm = ddim.reverse_process(model, normalized_trajs.shape, steps, one_minus_alphas, sd)
    return real_trajs, gen_trajs_norm * std + mean


def test(model, ddim, testData, mean, std, one_minus_alphas, steps, device, logger, dataset):
    """Generate the distributed test split and evaluate it on rank 0."""
    local_gen_trajs = []
    rank = dist.get_rank()

    with torch.inference_mode():
        for trajs in testData:
            _, gen_trajs = sample_batch(model, ddim, trajs, one_minus_alphas, steps, mean, std, device)
            local_gen_trajs.append(gen_trajs)

    local_tensor = torch.cat(local_gen_trajs, dim=0)
    all_gen_trajs = gather_trajs(local_tensor)

    if rank == 0:
        # DistributedSampler may pad the final shard; trim gathered padding.
        test_trajs_np = testData.dataset.numpy()
        all_gen_trajs = all_gen_trajs[:len(test_trajs_np)]
        evaluation(all_gen_trajs, test_trajs_np, dataset, logger)


def generate_reference(model, ddim, refData, one_minus_alphas, steps, mean, std, device, logger, dataset):
    """Generate real/reference pairs for the downstream rematching stage."""
    local_real_trajs, local_gen_trajs = [], []

    with torch.inference_mode():
        for trajs in refData:
            real_trajs, gen_trajs = sample_batch(
                model, ddim, trajs, one_minus_alphas, steps, mean, std, device
            )
            local_real_trajs.append(real_trajs)
            local_gen_trajs.append(gen_trajs)

    all_real_tensor = torch.cat(local_real_trajs, dim=0)
    all_gen_tensor = torch.cat(local_gen_trajs, dim=0)
    all_real_trajs = gather_trajs(all_real_tensor)
    all_gen_trajs = gather_trajs(all_gen_tensor)

    if dist.get_rank() == 0:
        ref_count = len(refData.dataset)
        all_real_trajs = all_real_trajs[:ref_count]
        all_gen_trajs = all_gen_trajs[:ref_count]

        # Pair axis layout: [sample, {real, generated}, length, coordinates].
        traj_pairs = np.stack((all_real_trajs, all_gen_trajs), axis=1).astype(np.float32, copy=False)
        os.makedirs(artifact_dir(dataset), exist_ok=True)
        output_path = artifact_path(dataset, "traj_pairs")
        np.save(output_path, traj_pairs)
        logger.info(f"Spatial reference trajectories generated and saved to {output_path}!")


def main():
    """Configure DDP and dispatch reference training, testing, or generation."""
    set_seed(1234)

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'ref'])
    parser.add_argument('--dataset', type=str, default='sz', choices=['sz', 'porto', 'cd'])
    args = parser.parse_args()
    dataset = args.dataset

    # ``torchrun`` assigns one local rank to each process.
    local_rank = int(os.environ["LOCAL_RANK"])
    device = setup_environment(local_rank)

    configs = yaml.safe_load(open(f'configs/ref_{dataset}.yaml', 'r', encoding='utf-8'))

    # YAML batch size is global; each rank receives an equal local share.
    device_num = torch.cuda.device_count()
    batch_size = configs['train']['batch_size'] // device_num
    train_steps = configs['diffusion']['ref_train_steps']
    sampling_steps = configs['diffusion']['ref_sampling_steps']

    ddim = DDIM(sampling_steps, device)
    alphas, alphas_bar_sqrt, one_minus_alphas_bar_sqrt = ddim.diffusion_config(train_steps)
    one_minus_alphas = 1 - alphas
    data_loader, val_loader, mean, std = dataloader_ddp(
        batch_size, device, dataset, args.mode
    )
    model_path = ref_checkpoint_path(dataset)

    model = RefModel(configs['model']['channel_size']).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if args.mode != 'train':
        model.module.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

    logger = None
    if local_rank == 0:
        create_directories(dataset)
        logger = get_logger(f'./logs/{dataset}/ref.log')
        if args.mode == 'train':
            logger.info(f'Reference model starts training!')
        elif args.mode == 'test':
            logger.info(f'Reference model starts testing!')

    if args.mode == 'train':
        train(
            model, ddim, data_loader, val_loader, mean, std,
            alphas_bar_sqrt, one_minus_alphas_bar_sqrt, one_minus_alphas, train_steps,
            device, logger, model_path, dataset,
            configs['train']['lr'], configs['train']['epochs'],
        )
    elif args.mode == 'test':
        test(model, ddim, data_loader, mean, std, one_minus_alphas, train_steps, device, logger, dataset)
    elif args.mode == 'ref':
        generate_reference(
            model, ddim, data_loader, one_minus_alphas, train_steps, mean, std, device, logger, dataset
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
