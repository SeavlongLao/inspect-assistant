"""
K折交叉验证：比"只分一次train/val"更可信的评估方式，
适合像本项目这样每个类别只有十几到几十张真实照片的小数据集场景。

原理：把 train/ 和 val/ 里的图片合并成一个总数据池，
按类别分层分成 K 份，轮流拿其中1份当验证集、其余K-1份训练，
重复K次，最后汇报K次准确率的均值和标准差——
每一张图片都被验证过恰好一次，比单次划分的结果更稳定、更能反映真实水平。

用法：
    python3 cross_validate.py            # 默认: fine模式(细分类别), 5折
    python3 cross_validate.py binary     # 二分类模式, 5折
    python3 cross_validate.py binary 10  # 二分类模式, 10折

注意：这个脚本只用来评估模型的"真实准确率区间"，跑完之后正式部署/演示用的模型
仍然用 train.py 训练（用全部train+val数据训练一次，数据用得更充分），
cross_validate.py 不会生成 checkpoint 文件。
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import StratifiedKFold

from dataset import DefectDataset, TRAIN_TRANSFORM, VAL_TRANSFORM
from model import build_model

HERE = os.path.dirname(os.path.abspath(__file__))


class PooledDataset(Dataset):
    """把一份 (path, label) 样本列表包装成Dataset，配合传入的transform使用。"""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def load_pooled_samples(data_root):
    """把 train/ 和 val/ 的图片路径+标签合并成一个总样本池。"""
    ds_train = DefectDataset(os.path.join(data_root, "train"))
    ds_val = DefectDataset(os.path.join(data_root, "val"))
    if ds_train.classes != ds_val.classes:
        raise ValueError(
            f"train和val的类别文件夹不一致: train={ds_train.classes}, val={ds_val.classes}"
        )
    return ds_train.samples + ds_val.samples, ds_train.classes


def train_one_fold(train_samples, val_samples, classes, epochs, batch_size, lr, use_pretrained, device):
    train_ds = PooledDataset(train_samples, TRAIN_TRANSFORM)
    val_ds = PooledDataset(val_samples, VAL_TRANSFORM)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 每一折内部单独算类别权重（用这一折的训练子集）
    counts = [0] * len(classes)
    for _, label in train_samples:
        counts[label] += 1
    total = sum(counts)
    weights = torch.tensor(
        [total / (len(counts) * c) if c > 0 else 0.0 for c in counts], dtype=torch.float32
    ).to(device)

    model, _ = build_model(num_classes=len(classes), use_pretrained=use_pretrained)
    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss(weight=weights)

    for _ in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total_n = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_n += labels.size(0)
    return correct / total_n if total_n else 0.0


def run_cv(mode="fine", k=5, epochs=15, batch_size=16, lr=1e-3, use_pretrained=True):
    data_root = os.path.join(HERE, "..", "data_binary" if mode == "binary" else "data")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples, classes = load_pooled_samples(data_root)
    labels = [label for _, label in samples]
    print(f"[模式: {mode}] 总样本数: {len(samples)}，类别: {classes}，{k}折交叉验证")

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_accs = []
    dummy_x = np.zeros(len(labels))

    for fold, (train_idx, val_idx) in enumerate(skf.split(dummy_x, labels), start=1):
        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]
        acc = train_one_fold(
            train_samples, val_samples, classes, epochs, batch_size, lr, use_pretrained, device
        )
        fold_accs.append(acc)
        print(f"[Fold {fold}/{k}] val_acc={acc:.3f}  (训练{len(train_samples)}张/验证{len(val_samples)}张)")

    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))
    print("-" * 40)
    print(f"{k}折交叉验证结果: 平均准确率 = {mean_acc:.3f} ± {std_acc:.3f}")
    print("（这个区间比单次train/val划分的结果更可信，可以直接写进报告/答辩PPT）")
    return mean_acc, std_acc


if __name__ == "__main__":
    cv_mode = sys.argv[1] if len(sys.argv) > 1 else "fine"
    cv_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run_cv(mode=cv_mode, k=cv_k)
