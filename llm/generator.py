"""
生成模块设计成"可插拔"：
- USE_REAL_LLM = False（默认）：用简单的模板拼接，纯离线可跑，方便在任何环境演示整条流程
- USE_REAL_LLM = True：调用本地部署的Qwen模型（对应Day3课件"大语言模型本地推理实战"
  和代码包里的 hf-qwen.py），需要你在自己电脑/服务器上有GPU且能联网下载模型权重

答辩/演示时可以直接说明："核心链路（识别->检索->生成）已经打通，
LLM生成部分默认用轻量模板保证可以离线演示，接入真实Qwen只需要把
USE_REAL_LLM改成True，模型调用的代码已经写好"。
"""
from prompt_template import build_prompt

USE_REAL_LLM = False


def _template_fallback(defect_label: str, confidence: float, user_desc: str, rules: list) -> str:
    top_rule = rules[0] if rules else None
    lines = [f"您好，经过智能识别，您反馈的问题类型判断为【{defect_label}】（识别置信度{confidence:.0%}）。"]
    if top_rule:
        lines.append(f"根据《{top_rule['title']}》：{top_rule['content']}")
    lines.append("如果您对处理方案有疑问，也可以补充更清晰的照片，我们会重新为您核实～给您带来不便，非常抱歉！")
    return "\n".join(lines)


def _call_real_qwen(prompt: str) -> str:
    """
    对应Day3代码包里的本地推理方式，示例（需要你本地环境能下载模型权重）：

        from transformers import AutoModelForCausalLM, AutoTokenizer
        MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto")

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=256)
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response

    这里先留空实现，避免在没有模型权重的环境里报错。
    """
    raise NotImplementedError("请在本地环境接入真实Qwen模型后启用 USE_REAL_LLM=True")


def generate_advice(defect_label: str, confidence: float, user_desc: str, rules: list) -> str:
    if USE_REAL_LLM:
        prompt = build_prompt(defect_label, confidence, user_desc, rules)
        return _call_real_qwen(prompt)
    return _template_fallback(defect_label, confidence, user_desc, rules)
