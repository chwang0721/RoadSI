# RoadSI

Source code for the KDD 2027 submission: **Road-Guided Stochastic Interpolants for Refined Trajectory Generation**

## Quick Start

### 1. Environment Setup

```bash
conda create -n roadsi python=3.11 -y
conda activate roadsi
pip install -r requirements.txt
```

### 2. Data Preparation

1. Download the preprocessed datasets from [Google Drive](https://drive.google.com/drive/folders/1rYG2pqUmC1vM6HXTc78FCrEpb7EPrU-p?usp=drive_link).
2. Place the dataset folders under `./data`.

## Project Structure

```text
RoadSI/
├── configs/                  Dataset-specific configuration files
├── models/                   Diffusion and stochastic-interpolant models
├── scripts/                  End-to-end training and evaluation scripts
├── road_network_utils.py     Road-network preprocessing utilities
├── run_ref.py                Reference trajectory generation
├── run_roadsi.py             RoadSI training and evaluation
├── traj_rematching.py        Trajectory re-matching
├── utils.py                  Data processing and evaluation utilities
└── requirements.txt          Python dependencies
```

## Training and Evaluation

Set `<dataset>` to `sz`, `porto`, or `cd`. The following examples use four GPUs.

### Step 1: Reference Trajectory Generation

```bash
# Train
torchrun --nproc_per_node=4 run_ref.py --mode train --dataset <dataset>

# Generate
torchrun --nproc_per_node=4 run_ref.py --mode ref --dataset <dataset>
```

### Step 2: Trajectory Re-matching

```bash
# Shenzhen
python traj_rematching.py --dataset sz --split_num 1 --num_workers 1

# Porto
python traj_rematching.py --dataset porto --split_num 16 --num_workers 8

# Chengdu
python traj_rematching.py --dataset cd --split_num 8 --num_workers 8
```

### Step 3: Road-Guided Trajectory Refinement

```bash
# Train
torchrun --nproc_per_node=4 run_roadsi.py --mode train --dataset <dataset>

# Evaluate
torchrun --nproc_per_node=4 run_roadsi.py --mode test --dataset <dataset>
```

Alternatively, run the complete pipeline with `scripts/run_sz.sh`, `scripts/run_porto.sh`, or `scripts/run_cd.sh`.
