#!/usr/bin/env python3
"""
快速检查bridge_dataset-train.tfrecord文件缺失情况
"""

import os
import sys

def quick_check():
    """快速检查缺失文件"""
    directory = "/data1/open-pi-zero/data"

    if not os.path.exists(directory):
        print(f"❌ 目录不存在: {directory}")
        return

    print(f"🔍 检查目录: {directory}")
    print("📁 检查文件: bridge_dataset-val.tfrecord-XXXX-of-01024")
    print("-" * 60)

    missing = []
    existing = []

    for i in range(128):
        filename = f"bridge_dataset-val.tfrecord-{i:05d}-of-00128"
        filepath = os.path.join(directory, filename)

        if os.path.exists(filepath):
            existing.append(i)
        else:
            missing.append(i)

    print(f"📊 统计结果:")
    print(f"   ✅ 存在: {len(existing)} 个文件")
    print(f"   ❌ 缺失: {len(missing)} 个文件")

    if missing:
        print(f"\n❌ 缺失的文件编号:")
        if len(missing) <= 50:
            print("   " + ", ".join(map(str, missing)))
        else:
            print(f"   前20个: {missing[:20]}")
            print(f"   ... (省略 {len(missing)-40} 个) ...")
            print(f"   后20个: {missing[-20:]}")

        # 保存到文件
        with open("missing_files_list1.txt", "w") as f:
            f.write("缺失的文件编号:\n")
            f.write("=" * 30 + "\n")
            for num in missing:
                f.write(f"bridge_dataset-train.tfrecord-{num:05d}-of-00128\n")
        print(f"\n💾 缺失文件列表已保存到: missing_files_list.txt")
    else:
        print("\n🎉 所有文件都存在！")

if __name__ == "__main__":
    quick_check()
