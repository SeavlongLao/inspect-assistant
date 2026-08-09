"""
把下载解压后的 MVTec AD 某个类别文件夹，整理成本项目需要的
data/train/<类别>/ 、 data/val/<类别>/ 结构。

用法：
    python3 import_mvtec.py /path/to/capsule

MVTec AD原始结构（以capsule为例）：
    capsule/train/good/*.png
    capsule/test/good/*.png
    capsule/test/crack/*.png
    capsule/test/scratch/*.png
    capsule/test/poke/*.png
    capsule/test/squeeze/*.png
    capsule/test/faulty_imprint/*.png

跑完这个脚本后，会在本项目的 data/train 和 data/val 下生成对应类别文件夹，
可以直接删掉原来的合成演示图片，重新跑 model/train.py。

注意：不同物体类别(bottle/capsule/hazelnut...)的缺陷类型名字不一样，
脚本会自动读取 test/ 下有哪些子文件夹，不需要手动改代码。
"""
import os
import sys
import shutil
import random

VAL_RATIO = 0.2  # 每类留20%做验证集


def collect_images(folder):
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    return [f for f in os.listdir(folder) if f.lower().endswith(exts)]


def copy_split(src_folder, dst_train_dir, dst_val_dir, seed=42):
    images = collect_images(src_folder)
    random.seed(seed)
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_RATIO))
    val_files = images[:n_val]
    train_files = images[n_val:]

    os.makedirs(dst_train_dir, exist_ok=True)
    os.makedirs(dst_val_dir, exist_ok=True)

    for f in train_files:
        shutil.copy2(os.path.join(src_folder, f), os.path.join(dst_train_dir, f))
    for f in val_files:
        shutil.copy2(os.path.join(src_folder, f), os.path.join(dst_val_dir, f))

    return len(train_files), len(val_files)


def main(mvtec_category_root):
    here = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(here, "data")

    test_root = os.path.join(mvtec_category_root, "test")
    if not os.path.isdir(test_root):
        print(f"找不到 {test_root}，请确认路径指向的是解压后的类别文件夹（比如 .../capsule）")
        return

    # test/ 下每个子文件夹名就是一个类别（包括"good"=正常）
    defect_types = sorted(
        d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))
    )

    print(f"发现的类别: {defect_types}")
    print("开始整理...")

    for defect in defect_types:
        # MVTec的"good"就是正常样本，改名成normal，其余类别名保持原样
        target_name = "normal" if defect == "good" else defect
        src = os.path.join(test_root, defect)
        dst_train = os.path.join(data_root, "train", target_name)
        dst_val = os.path.join(data_root, "val", target_name)
        n_train, n_val = copy_split(src, dst_train, dst_val)
        print(f"  [{defect} -> {target_name}] train={n_train}, val={n_val}")

    # train/good 里也有额外的正常样本，一并补充进 normal 类别（不参与val，避免拆分逻辑重复）
    train_good = os.path.join(mvtec_category_root, "train", "good")
    if os.path.isdir(train_good):
        dst_train_normal = os.path.join(data_root, "train", "normal")
        os.makedirs(dst_train_normal, exist_ok=True)
        count = 0
        for f in collect_images(train_good):
            shutil.copy2(os.path.join(train_good, f), os.path.join(dst_train_normal, f))
            count += 1
        print(f"  [train/good 额外补充 -> normal] +{count} 张")

    print("\n整理完成！现在 data/train 和 data/val 下已经是真实照片。")
    print("下一步：删掉原来我生成的合成图片（如果还没删的话），然后重新跑：")
    print("  cd model && python train.py")
    print("\n注意：如果类别数量/名字变了，记得同步更新 rag/policies.json 和")
    print("pipeline.py 里的 LABEL_CN 字典，让规则和展示名称跟新类别对应上。")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python3 import_mvtec.py /path/to/mvtec/capsule")
        sys.exit(1)
    main(sys.argv[1])
