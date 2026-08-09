import os
import json
import torch
from PIL import Image

from model import build_model
from dataset import VAL_TRANSFORM

HERE = os.path.dirname(os.path.abspath(__file__))

_cache = {}  # mode -> (model, classes)


def _paths_for(mode: str):
    if mode == "binary":
        return os.path.join(HERE, "checkpoint_binary.pt"), os.path.join(HERE, "labels_binary.json")
    return os.path.join(HERE, "checkpoint.pt"), os.path.join(HERE, "labels.json")


def _load(mode: str = "fine"):
    if mode not in _cache:
        ckpt_path, labels_path = _paths_for(mode)
        with open(labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        classes = meta["classes"]
        used_pretrained = meta.get("used_pretrained", False)
        # 推理时不需要重新下载权重，直接搭建同结构的模型骨架，再加载训练好的参数
        model, _ = build_model(num_classes=len(classes), use_pretrained=used_pretrained, download_pretrained=False)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        _cache[mode] = (model, classes)
    return _cache[mode]


def classify_image(image_path_or_pil, mode: str = "fine"):
    """返回 (类别名, 置信度)。mode="fine"用细分类别模型，mode="binary"用二分类模型。"""
    model, classes = _load(mode)
    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil).convert("RGB")
    else:
        img = image_path_or_pil.convert("RGB")
    x = VAL_TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        idx = probs.argmax().item()
    return classes[idx], float(probs[idx])


if __name__ == "__main__":
    import sys
    mode_arg = sys.argv[2] if len(sys.argv) > 2 else "fine"
    label, conf = classify_image(sys.argv[1], mode=mode_arg)
    print(f"预测类别: {label} (置信度 {conf:.2f})")
