"""Shared logging, distributed-runtime, and reproducibility utilities."""

import datetime
import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist


def get_logger(filename, verbosity=1, name=None):
    """Create a logger that writes identical messages to a file and stderr."""
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def setup_environment(local_rank):
    """Initialize NCCL and bind this process to its local CUDA device."""
    device = torch.device("cuda", local_rank)
    # Bind before process-group initialization so NCCL can select the device
    # correctly for collectives such as barrier().
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        device_id=device,
        timeout=datetime.timedelta(seconds=36000),
    )
    return device


def create_directories(dataset):
    """Create the standard log and checkpoint directories for a dataset."""
    os.makedirs(f"./logs/{dataset}", exist_ok=True)
    os.makedirs(f"./checkpoints/{dataset}", exist_ok=True)


def gather_trajs(local_trajs_tensor):
    """Gather rank-local trajectory batches on rank 0 in sampler order.

    Returns a NumPy array on rank 0 and ``None`` on all other ranks.
    """
    world_size = dist.get_world_size()
    if world_size == 1:
        return local_trajs_tensor.detach().cpu().numpy()

    rank = dist.get_rank()
    gathered_results = [torch.empty_like(local_trajs_tensor) for _ in range(world_size)] if rank == 0 else None
    dist.gather(local_trajs_tensor, gather_list=gathered_results, dst=0)
    if rank != 0:
        return None

    # Interleave ranks to reconstruct the order produced by DistributedSampler.
    all_trajs = torch.stack(gathered_results, dim=1).flatten(0, 1)
    return all_trajs.detach().cpu().numpy()


def set_seed(seed: int = 42):
    """Seed Python, NumPy, and PyTorch and request deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
