"""
生成演示用的合成图片数据集。

真实使用时，请把 data/train/<类别名>/ 和 data/val/<类别名>/ 下的图片
换成你自己拍摄的真实商品照片，文件夹结构保持不变即可，其余代码无需改动。

这里生成的图片只是为了让整个流程（训练->推理->检索->生成建议）能跑通演示，
本身不具备真实的"外观质检"含义。
"""
import os
import random
from PIL import Image, ImageDraw

CATEGORIES = ["normal", "scratch", "crack", "stain", "missing_part"]
IMG_SIZE = 96


def make_base(color):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color)
    return img


def draw_normal(draw):
    pass  # 纯色底图，不加任何"缺陷"笔画


def draw_scratch(draw):
    for _ in range(random.randint(2, 4)):
        x1, y1 = random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE)
        x2, y2 = x1 + random.randint(-30, 30), y1 + random.randint(-30, 30)
        draw.line([(x1, y1), (x2, y2)], fill=(20, 20, 20), width=1)


def draw_crack(draw):
    x, y = IMG_SIZE // 2, IMG_SIZE // 2
    for _ in range(6):
        nx, ny = x + random.randint(-15, 15), y + random.randint(-15, 15)
        draw.line([(x, y), (nx, ny)], fill=(0, 0, 0), width=2)
        x, y = nx, ny


def draw_stain(draw):
    cx, cy = random.randint(20, IMG_SIZE - 20), random.randint(20, IMG_SIZE - 20)
    r = random.randint(8, 18)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(90, 60, 30))


def draw_missing_part(draw):
    w, h = random.randint(15, 25), random.randint(15, 25)
    x, y = random.randint(0, IMG_SIZE - w), random.randint(0, IMG_SIZE - h)
    draw.rectangle([x, y, x + w, y + h], fill=(255, 255, 255))


DRAW_FN = {
    "normal": draw_normal,
    "scratch": draw_scratch,
    "crack": draw_crack,
    "stain": draw_stain,
    "missing_part": draw_missing_part,
}


def gen_split(root, n_per_class, seed):
    random.seed(seed)
    for cat in CATEGORIES:
        out_dir = os.path.join(root, cat)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n_per_class):
            base_color = (
                random.randint(150, 210),
                random.randint(150, 210),
                random.randint(150, 210),
            )
            img = make_base(base_color)
            draw = ImageDraw.Draw(img)
            DRAW_FN[cat](draw)
            img.save(os.path.join(out_dir, f"{cat}_{i:03d}.png"))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    gen_split(os.path.join(here, "train"), n_per_class=60, seed=42)
    gen_split(os.path.join(here, "val"), n_per_class=15, seed=123)
    print("演示数据生成完成：data/train 和 data/val")
