#!/bin/bash
export PYTHONPATH="/data1/open-pi-zero:$PYTHONPATH"
# 评估刚训练的模型脚本
# 根据你的训练配置进行调整

# 训练时使用的配置
LORA=True            # 如果训练时用了 lora，设为 True
QUANTIZE=True        # 如果训练时用了 quantize，设为 True
USE_BF16=False       # 评估时建议用 False，与训练一致
USE_COMPILE=False    # 评估时可以关闭，加快启动速度

# 你的 checkpoint 路径
CHECKPOINT_PATH="/data1/open-pi-zero/results/test/checkpoint/step832.pt"

# 要测试的任务（从下面列表中选择一个或多个）
TASKS=(
    "widowx_carrot_on_plate"
    # "widowx_put_eggplant_in_basket"
    # "widowx_spoon_on_towel"
    # "widowx_stack_cube"
)

# 评估的episode数量（可以先用较小的数字测试，如10）
N_EVAL_EPISODE=10   # 完整评估用240

for TASK in ${TASKS[@]}; do
    echo "========================================="
    echo "Evaluating task: $TASK"
    echo "========================================="

    CUDA_VISIBLE_DEVICES=0 HYDRA_FULL_ERROR=1 python \
        scripts/run.py \
        --config-name=bridge \
        --config-path=../config/eval \
        device=cuda:0 \
        seed=42 \
        n_eval_episode=$N_EVAL_EPISODE \
        n_video=$N_EVAL_EPISODE \
        env.task=$TASK \
        lora=$LORA \
        quantize=$QUANTIZE \
        horizon_steps=4 \
        act_steps=4 \
        use_bf16=$USE_BF16 \
        use_torch_compile=$USE_COMPILE \
        name=my_test_model \
        checkpoint_path=$CHECKPOINT_PATH

    echo ""
    echo "Task $TASK completed!"
    echo ""
done

echo "All evaluations completed!"

