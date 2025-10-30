#!/bin/bash

# no wandb logging
# logging GPU memory usage
# smaller global batch size
# small resource for dataloading
# try saving model
export PYTHONPATH="/data1/open-pi-zero:$PYTHONPATH"

# first batch will take a while with torch.compile as model being compiled
CUDA_VISIBLE_DEVICES=0 HYDRA_FULL_ERROR=1 python \
    scripts/run.py \
    --config-name=bridge \
    device=cuda:0 \
    debug=True \
    wandb=null \
    log_dir=results/test/ \
    global_batch_size=16 \
    per_device_batch_size=8 \
    flow_sampling=beta \
    data.train.shuffle_buffer_size=10000 \
    data.train.num_parallel_calls=10 \
    eval_freq=32 \
    eval_size=64 \
    save_model_freq=128 \
    save_model_start=0 \
    lora=True\
    quantize=True \
    use_torch_compile=False \
    use_bf16=False \
    use_amp=True \
    use_ema=True \
    ema_decay=0.99 \
    ema_device=cuda \
    use_swa=False \
    swa_start=0 \
    swa_freq=2 \
    swa_device=cpu \
    action_lr_scheduler.warmup_steps=0 \
    vlm_lr_scheduler.warmup_steps=0 \
    resume_checkpoint_path="./results/test/checkpoint/step8960.pt"
