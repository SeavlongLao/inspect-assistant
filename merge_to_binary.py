"""
把 data/train/<细分类别>/ 和 data/val/<细分类别>/ 合并成二分类结构：
    data_binary/train/normal/       <- 原normal文件夹直接复制
    data_binary/train/defective/    <- 其他所有缺陷类别的图片全部合并到这里
    data_binary/val/normal/
    data_binary/val/defective/

不会修改/删除原来的细分类别文件夹，原始数据还在，可以随时切回去。

用法：
    python3 merge_to_binary.py
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ROOT = os.path.join(HERE, "data")
DST_ROOT = os.path.join(HERE, "data_binary")

NORMAL_FOLDER_NAME = "normal"


def merge_split(split_name: str):
    src_split = os.path.join(SRC_ROOT, split_name)
    dst_normal = os.path.join(DST_ROOT, split_name, "normal")
    dst_defective = os.path.join(DST_ROOT, split_name, "defective")

    # 先清空目标文件夹，避免上次运行残留的旧文件跟这次的新文件混在一起
    if os.path.isdir(dst_normal):
        shutil.rmtree(dst_normal)
    if os.path.isdir(dst_defective):
        shutil.rmtree(dst_defective)
    os.makedirs(dst_normal, exist_ok=True)
    os.makedirs(dst_defective, exist_ok=True)

    if not os.path.isdir(src_split):
        print(f"跳过：找不到 {src_split}")
        return

    categories = sorted(
        d for d in os.listdir(src_split) if os.path.isdir(os.path.join(src_split, d))
    )

    counts = {"normal": 0, "defective": 0}
    for cat in categories:
        cat_dir = os.path.join(src_split, cat)
        dst_dir = dst_normal if cat == NORMAL_FOLDER_NAME else dst_defective
        bucket = "normal" if cat == NORMAL_FOLDER_NAME else "defective"
        for fname in os.listdir(cat_dir):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            # 加上原类别名前缀，避免不同缺陷类别之间文件名(如 000.png)互相覆盖
            new_name = f"{cat}_{fname}"
            shutil.copy2(os.path.join(cat_dir, fname), os.path.join(dst_dir, new_name))
            counts[bucket] += 1

    print(f"[{split_name}] normal={counts['normal']}, defective={counts['defective']} "
          f"(来自 {[c for c in categories if c != NORMAL_FOLDER_NAME]})")


if __name__ == "__main__":
    merge_split("train")
    merge_split("val")
    print(f"\n合并完成，二分类数据已生成在: {DST_ROOT}")
    print("接下来用这份数据重新训练，把 model/train.py 里的 DATA_ROOT 指向 data_binary 即可"
          "（已经在train.py里加了开关，见下方说明）。")
