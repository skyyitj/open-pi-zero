#!/bin/bash
export WANDB__SERVICE_WAIT=300

# GPU check
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
NUM_GPU="$(nvidia-smi --list-gpus | wc -l)"
echo "NUM_GPU=$NUM_GPU"
export PYTHONPATH="/data1/open-pi-zero:$PYTHONPATH"

# Set NCCL environment variables for better debugging and stability
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1  # Disable InfiniBand (if not available)
export NCCL_P2P_DISABLE=0  # Enable P2P communication between GPUs
export NCCL_SOCKET_IFNAME=lo  # Use loopback interface for single-node

# For single-node multi-GPU training, use localhost
export MASTER_ADDR=127.0.0.1
find_free_port() {
    python -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(('', 0)); port = s.getsockname()[1]; s.close(); print(port)"
}
export MASTER_PORT=$(find_free_port)

echo "MASTER_ADDR=$MASTER_ADDR"
echo "MASTER_PORT=$MASTER_PORT"

# run script with selected configuration using torchrun
HYDRA_FULL_ERROR=1 torchrun \
  --nnodes=1 \
  --nproc_per_node=$NUM_GPU \
  --rdzv_id=$RANDOM \
  --rdzv_backend=c10d \
  --max-restarts=3 \
  --standalone \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  scripts/run.py \
  --config-name=bridge \
  action_lr=0.00005 \
  vlm_lr=0.00005 \
  flow_sampling=beta \
  use_torch_compile=True \
  use_bf16=True \
  use_amp=True  \
  wandb=null
