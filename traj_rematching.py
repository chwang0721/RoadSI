"""Rematch generated references to real trajectories with batchwise assignment."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
from numba import njit, prange
from scipy.optimize import linear_sum_assignment

from utils import artifact_dir, artifact_path


def load_traj_pairs(dataset):
    """Load real/generated trajectory pairs saved by reference generation."""
    file_path = artifact_path(dataset, "traj_pairs")
    traj_pairs = np.load(file_path).astype(np.float32)
    real_trajs = traj_pairs[:, 0]
    gen_trajs = traj_pairs[:, 1]
    return real_trajs, gen_trajs


@njit(parallel=True)
def compute_space_costs_numba(gen_trajs, real_trajs):
    """Compute all pairwise mean point distances within one trajectory batch."""
    B, L, _ = gen_trajs.shape
    space_costs = np.empty((B, B), dtype=np.float32)

    for i in prange(B):
        for j in range(B):
            space_sum = 0.0
            for t in range(L):
                dx0 = gen_trajs[j, t, 0] - real_trajs[i, t, 0]
                dx1 = gen_trajs[j, t, 1] - real_trajs[i, t, 1]
                space_sum += (dx0 * dx0 + dx1 * dx1) ** 0.5
            space_costs[i, j] = space_sum / L

    return space_costs


def match_one_batch(args):
    """Find the minimum-cost one-to-one assignment for one trajectory batch."""
    real_trajs, gen_trajs = args
    space_costs = compute_space_costs_numba(gen_trajs, real_trajs)
    row_ind, col_ind = linear_sum_assignment(space_costs)
    matched_pairs = [(real_trajs[i], gen_trajs[j]) for i, j in zip(row_ind, col_ind)]
    return matched_pairs


def match(all_real_trajs, all_gen_trajs, split_num, num_workers):
    """Rematch trajectories independently within equally sized data splits.

    Splitting bounds the quadratic assignment matrix; more splits reduce peak
    memory but also restrict candidate matches to the corresponding split.
    """
    split_real_trajs = np.array_split(all_real_trajs, split_num)
    split_gen_trajs = np.array_split(all_gen_trajs, split_num)

    batch_inputs = list(zip(split_real_trajs, split_gen_trajs))
    if num_workers == 1:
        results = [match_one_batch(batch_input) for batch_input in batch_inputs]
    else:
        with Pool(processes=num_workers) as pool:
            results = pool.map(match_one_batch, batch_inputs)
    matched_traj_pairs = []
    for batch_pairs in results:
        matched_traj_pairs.extend(batch_pairs)

    return np.array(matched_traj_pairs, dtype=np.float32)


def main():
    """Parse rematching options and save the matched trajectory pairs."""
    parser = argparse.ArgumentParser()
    # Recommended values balance assignment quality and memory for each dataset.
    parser.add_argument('--split_num', type=int, default=1)  # SZ: 1, Porto: 16, Chengdu: 8.
    parser.add_argument('--dataset', type=str, default='sz', choices=['sz', 'porto', 'cd'])
    parser.add_argument('--num_workers', type=int, default=1)
    args = parser.parse_args()

    dataset = args.dataset
    num_workers = min(args.num_workers, args.split_num)

    real_trajs, gen_trajs = load_traj_pairs(dataset)
    matched_traj_pairs = match(real_trajs, gen_trajs, args.split_num, num_workers)
    output_path = artifact_path(dataset, "matched_traj_pairs")
    os.makedirs(artifact_dir(dataset), exist_ok=True)
    np.save(output_path, matched_traj_pairs)


if __name__ == "__main__":
    main()
