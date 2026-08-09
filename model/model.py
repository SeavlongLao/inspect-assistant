import torch.nn as nn
import torchvision.models as tv_models


class DefectCNN(nn.Module):
    """一个简单的从零训练CNN，对应Day1课程里的卷积神经网络基础内容。

    没有使用任何预训练权重，完全离线可训练。
    仅在没有网络下载预训练权重时作为兜底方案使用——
    真实照片数据量小、纹理复杂时，效果通常不如下面的迁移学习模型好。
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),  # 自适应池化，不依赖固定输入尺寸
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(num_classes: int, use_pretrained: bool = True, download_pretrained: bool = True):
    """
    优先使用ResNet18迁移学习（在ImageNet上预训练过），
    真实照片数据量小的情况下，效果比从零训练的小CNN好得多。

    - 冻结大部分卷积层，只微调最后一个block(layer4)和分类头(fc)，
      这样几十张图片也能训练出不错的效果，不容易过拟合。
    - 如果当前环境没有网络、下载不了预训练权重，会自动回退到
      DefectCNN（从零训练），保证代码不会因为断网而跑不起来。
    - use_pretrained 决定用哪种网络结构（ResNet18 还是自定义CNN）；
      download_pretrained 决定是否需要联网下载ImageNet初始权重——
      推理阶段马上会用训练好的checkpoint覆盖参数，不需要真的下载，
      传 download_pretrained=False 可以跳过联网这一步。

    返回: (model, used_pretrained: bool)
    """
    if use_pretrained:
        try:
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if download_pretrained else None
            net = tv_models.resnet18(weights=weights)

            # 冻结除了layer4和fc之外的所有参数
            for name, param in net.named_parameters():
                if not (name.startswith("layer4") or name.startswith("fc")):
                    param.requires_grad = False

            net.fc = nn.Linear(net.fc.in_features, num_classes)
            print("使用ResNet18预训练权重做迁移学习（冻结前几层，微调layer4+fc）")
            return net, True
        except Exception as e:
            print(f"下载/加载预训练权重失败（{e}），回退到从零训练的CNN")

    return DefectCNN(num_classes), False
