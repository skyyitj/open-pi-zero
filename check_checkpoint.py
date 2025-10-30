#!/usr/bin/env python3
"""
测试脚本：验证checkpoint加载方式
"""

import torch
from omegaconf import OmegaConf
from src.model.vla.pizero import PiZeroInference

# 配置
checkpoint_path = "/data1/open-pi-zero/results/test/checkpoint/step832.pt"
config_path = "config/eval/bridge.yaml"

print("="*80)
print("Loading checkpoint to inspect...")
print("="*80)

# 1. 先看checkpoint里有什么
data = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
print(f"\nCheckpoint keys: {data.keys()}")
print(f"Number of model parameters: {len(data['model'])}")

# 检查一些关键层的shape
sample_keys = [
    "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight",
    "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.lora_A",
    "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.lora_B",
]

print("\nSample weight shapes in checkpoint:")
for key in sample_keys:
    if key in data['model']:
        print(f"  {key}: {data['model'][key].shape}")
    else:
        print(f"  {key}: NOT FOUND")

# 检查是否有量化相关的键
quant_keys = [k for k in data['model'].keys() if any(x in k for x in ['quant_state', 'absmax', 'quant_map'])]
print(f"\nNumber of quantization-related keys: {len(quant_keys)}")
if quant_keys:
    print(f"Sample quant keys: {quant_keys[:3]}")

print("\n" + "="*80)
print("Testing loading methods...")
print("="*80)

# 加载配置
cfg = OmegaConf.load(config_path)
# 确保使用与训练时相同的配置
cfg.quantize = True
cfg.lora = True
cfg.use_bf16 = False

print(f"\nConfig: quantize={cfg.quantize}, lora={cfg.lora}, use_bf16={cfg.use_bf16}")

# 方法1: 先移到GPU再加载checkpoint (推荐)
print("\n" + "-"*80)
print("Method 1: Move to GPU first, then load checkpoint")
print("-"*80)
try:
    model = PiZeroInference(cfg, use_ddp=False)
    device = torch.device("cuda:0")
    dtype = torch.float32

    print("Moving model to GPU (triggering quantization)...")
    model.to(dtype)
    model.to(device)

    print("Loading checkpoint...")
    data_clean = {k.replace("_orig_mod.", ""): v for k, v in data["model"].items()}
    missing, unexpected = model.load_state_dict(data_clean, strict=False)

    print(f"✓ Success!")
    print(f"  Missing keys: {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")

    if missing:
        print(f"  First few missing: {missing[:3]}")
    unexpected_non_quant = [k for k in unexpected if not any(x in k for x in ['quant_state', 'absmax', 'quant_map', 'nested'])]
    if unexpected_non_quant:
        print(f"  Unexpected non-quant keys: {unexpected_non_quant[:3]}")

    del model
    torch.cuda.empty_cache()

except Exception as e:
    print(f"✗ Failed: {str(e)[:200]}")

print("\n" + "="*80)
print("Recommendation:")
print("="*80)
print("Based on the test results above, the working method should be used in eval.py")

