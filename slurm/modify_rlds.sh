#!/bin/bash

# increase limit on number of files opened in parallel to 20k --> conversion opens up to 1k temporary files in /tmp to store dataset during conversion
#ulimit -n 20000
#
## dataset: bridge_dataset, or fractal20220817_data
#uv run python scripts/data/modify_rlds_dataset.py \
#    --dataset=bridge_dataset \
#    --data_dir=$VLA_DATA_DIR \
#    --target_dir=$VLA_DATA_DIR/resize_224 \
#    --mods=resize_and_jpeg_encode \
#    --n_workers=40 \
#    --max_episodes_in_memory=200
# 1) 提高文件句柄上限（处理很多 TFRecord 时很有用）
ulimit -n 20000
export PYTHONPATH="/data1/open-pi-zero:$PYTHONPATH"
# 2) 运行预处理脚本（无 Slurm 版本）
# 假设你已在 open-pi-zero 仓库根目录，且已装好依赖
# --dataset=bridge_dataset 代表会在 $VLA_DATA_DIR/bridge_dataset/1.0.0 里找数据
# 输出到 $VLA_DATA_DIR/resize_224/bridge_dataset/1.0.0

python scripts/data/modify_rlds_dataset.py \
  --dataset=bridge_dataset \
  --data_dir="$VLA_DATA_DIR" \
  --target_dir="$VLA_DATA_DIR/resize_224" \
  --mods=resize_and_jpeg_encode \
  --n_workers=1 \
  --max_episodes_in_memory=100