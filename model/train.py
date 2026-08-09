import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DefectDataset, TRAIN_TRANSFORM, VAL_TRANSFORM
from model import build_model

HERE = os.path.dirname(os.path.abspath(__file__))


def main(epochs=15, batch_size=16, lr=1e-3, use_pretrained=True, mode="fine"):
    """
    mode="fine"   : 用 data/ 下的细分类别（crack/scratch/poke/...），适合缺陷类型
                    样本数量比较均衡、每类都有一定数量真实照片的情况
    mode="binary" : 用 data_binary/ 下的二分类（normal/defective，需要先跑
                    merge_to_binary.py 生成），适合细分类别样本太少、
                    精细分类学不动的情况——具体是什么问题交给用户描述+RAG判断
    """
    if mode == "binary":
        data_root = os.path.join(HERE, "..", "data_binary")
        ckpt_path = os.path.join(HERE, "checkpoint_binary.pt")
        labels_path = os.path.join(HERE, "labels_binary.json")
    else:
        data_root = os.path.join(HERE, "..", "data")
        ckpt_path = os.path.join(HERE, "checkpoint.pt")
        labels_path = os.path.join(HERE, "labels.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = DefectDataset(os.path.join(data_root, "train"), transform=TRAIN_TRANSFORM)
    val_set = DefectDataset(os.path.join(data_root, "val"), transform=VAL_TRANSFORM)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # 类别加权：样本少的类别权重更高，避免模型只学会预测样本最多的类别（比如normal）
    counts = train_set.class_counts()
    total = sum(counts)
    weights = torch.tensor([total / (len(counts) * c) for c in counts], dtype=torch.float32)
    print(f"[模式: {mode}] 数据目录: {data_root}")
    print("类别样本数:", dict(zip(train_set.classes, counts)))
    print("对应的loss权重:", dict(zip(train_set.classes, [round(w, 2) for w in weights.tolist()])))

    model, used_pretrained = build_model(num_classes=len(train_set.classes), use_pretrained=use_pretrained)
    model = model.to(device)
    weights = weights.to(device)

    # 只优化需要梯度的参数（用了预训练模型时，大部分层是冻结的）
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)

        model.eval()
        correct, total_n = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total_n += labels.size(0)
        acc = correct / total_n if total_n else 0.0
        scheduler.step(acc)
        print(f"[epoch {epoch}/{epochs}] train_loss={total_loss/len(train_set):.4f} val_acc={acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), ckpt_path)

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"classes": train_set.classes, "used_pretrained": used_pretrained}, f, ensure_ascii=False)
    print(f"训练完成，最佳验证准确率 {best_acc:.3f}，模型已保存到 {ckpt_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fine"
    main(mode=mode)
