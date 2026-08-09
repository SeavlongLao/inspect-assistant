import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224  # 匹配ResNet18预训练时用的输入尺寸，迁移学习效果更好

# ImageNet预训练模型要求用它训练时的均值/方差做归一化
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 训练集：加数据增强（翻转、旋转、颜色抖动），缓解真实照片数据量少的问题
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# 验证/推理：不做随机增强，只做确定性的resize+归一化
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# 兼容旧代码里 `from dataset import TRANSFORM` 的写法
TRANSFORM = VAL_TRANSFORM


class DefectDataset(Dataset):
    """从 root/<类别名>/*.png(jpg) 结构里读取图片。"""

    def __init__(self, root: str, transform=None):
        self.samples = []
        self.transform = transform if transform is not None else VAL_TRANSFORM
        self.classes = sorted(
            d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        for cls in self.classes:
            cls_dir = os.path.join(root, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def class_counts(self):
        counts = [0] * len(self.classes)
        for _, label in self.samples:
            counts[label] += 1
        return counts
