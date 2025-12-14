#!/bin/bash
#SBATCH --job-name=modgpt-8gpu-tam-mal
#SBATCH --account=PAS2836
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=quad
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail

echo "Start: $(date)"
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

# Use Muge's shared repo on ESS
cd "/fs/ess/PAS2836/mugezhang/code/modded-nanogpt"

# Conda env
module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ipagpt_training

# Comms / threading  ✅ TCP fallback (avoid IB handshake crashes)
export OMP_NUM_THREADS=4
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
unset NCCL_SOCKET_IFNAME
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_NSOCKS_PERTHREAD=2
export NCCL_MIN_NRINGS=8

# Dataset paths
DATA_DIR="/fs/scratch/PAS2836/krishnakb/ipa_gpt_data/tokenized_bin/tam_mal_ipa"
TRAIN_FILES="${DATA_DIR}/data_train_*.bin"
VAL_FILES="${DATA_DIR}/data_val_*.bin"

# Rendezvous (pin a known-good port)
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
MASTER_PORT=29500
NNODES=$SLURM_JOB_NUM_NODES
NODE_RANK=$SLURM_NODEID

srun --ntasks-per-node=1 python -m torch.distributed.run \
  --nnodes="${NNODES}" \
  --nproc-per-node=4 \
  --node_rank="${NODE_RANK}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --rdzv_id "${SLURM_JOB_ID}" \
  train_gpt_medium.py \
  --train_files "${TRAIN_FILES}" \
  --val_files "${VAL_FILES}" \
  --num_iterations 39549 \
  --val_loss_every 500 \
  --vocab_size 50000 \
  --output_dir "/fs/scratch/PAS2836/krishnakb/ipa_gpt_models/checkpoints/tam_mal_gpt2" \
  --save_checkpoint

echo "End: $(date)"