"""
完整流程：图片 + 用户描述 -> 图像分类 -> 规则检索(RAG) -> 生成客服建议(LLM)

支持两种图像分类模式（对应 model/train.py 里的 mode 参数）：
- mode="fine"   : 细分类别（crack/scratch/poke/...），适合每个缺陷类型
                  都有一定数量真实照片、模型能学出区分度的情况
- mode="binary" : 二分类（normal/defective），适合细分类别样本太少的情况——
                  图像只负责判断"有没有问题"，具体是什么问题主要依据用户的文字
                  描述做RAG检索，是更贴合小数据量场景的设计。
                  如果图像认为"正常"但用户描述明显指向某个具体问题，
                  会标记为"疑似XX，建议核实"，而不是简单地各说各话。

用法示例：
    python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗"
    python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗" binary
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm"))

from infer import classify_image        # noqa: E402
from retriever import retrieve          # noqa: E402
from generator import generate_advice   # noqa: E402


LABEL_CN = {
    # 原始演示用的5类
    "normal": "外观正常",
    "scratch": "轻微划痕",
    "crack": "裂痕/结构性损坏",
    "stain": "污渍",
    "missing_part": "零件缺失",
    # MVTec AD capsule类别对应的中文名（用import_mvtec.py导入真实数据后会用到）
    "poke": "戳伤/局部凹陷",
    "squeeze": "挤压变形",
    "faulty_imprint": "印刷缺陷",
    # 二分类模式
    "defective": "存在外观异常",
}

# 检索分数超过这个阈值，才认为"用户描述强烈指向某个具体问题"
MISMATCH_SCORE_THRESHOLD = 0.3


def _short_title(rule: dict) -> str:
    return rule["title"].replace("处理规则", "").replace("规则", "")


def run_pipeline(image_path, user_desc: str, top_k: int = 2, mode: str = "fine") -> dict:
    label, confidence = classify_image(image_path, mode=mode)
    label_cn = LABEL_CN.get(label, label)

    if mode == "binary":
        # 检索时把用户描述放在前面，具体问题类型主要靠文字判断
        query = f"{user_desc} {label_cn}"
        rules = retrieve(query, top_k=top_k)
        top_rule = rules[0] if rules else None

        if label == "defective":
            # 图像已确认有问题，具体是哪种问题以检索到的最相关规则为准
            display_label = _short_title(top_rule) if top_rule else label_cn
        elif top_rule and top_rule["score"] > MISMATCH_SCORE_THRESHOLD and top_rule["id"] != "P05":
            # 图像认为外观正常，但用户描述明显指向某个具体问题 —— 图文不一致，标记出来而不是忽略
            display_label = f"疑似{_short_title(top_rule)}（图片未见明显异常，建议补充更清晰照片核实）"
        else:
            display_label = label_cn
    else:
        query = f"{label_cn} {user_desc}"
        rules = retrieve(query, top_k=top_k)
        display_label = label_cn

    advice = generate_advice(display_label, confidence, user_desc, rules)
    return {
        "defect_label": label,
        "defect_label_cn": display_label,
        "confidence": confidence,
        "matched_rules": rules,
        "advice": advice,
    }


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "data/val/crack/crack_000.png"
    desc = sys.argv[2] if len(sys.argv) > 2 else "东西到手就有裂痕"
    run_mode = sys.argv[3] if len(sys.argv) > 3 else "fine"
    result = run_pipeline(img_path, desc, mode=run_mode)

    print("=" * 40)
    print(f"识别结果: {result['defect_label_cn']} (置信度 {result['confidence']:.0%})")
    print("-" * 40)
    print("匹配到的规则:")
    for r in result["matched_rules"]:
        print(f"  [{r['id']}] {r['title']} (相关度 {r['score']:.2f})")
    print("-" * 40)
    print("生成的客服建议:")
    print(result["advice"])
    print("=" * 40)
