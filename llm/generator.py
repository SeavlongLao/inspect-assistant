"""
回复生成模块。

- USE_REAL_LLM = False（默认）：用固定模板拼接回复，可离线运行
- USE_REAL_LLM = True：预留给本地部署的Qwen模型。目前尚未实现，
  需要先完成 _call_real_qwen，否则会抛出 NotImplementedError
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
    本地推理的参考写法（尚未实现，也未经测试；需要能下载模型权重）：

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

    """
    raise NotImplementedError("尚未接入Qwen模型，请先实现 _call_real_qwen")


def generate_advice(defect_label: str, confidence: float, user_desc: str, rules: list) -> str:
    if USE_REAL_LLM:
        prompt = build_prompt(defect_label, confidence, user_desc, rules)
        return _call_real_qwen(prompt)
    return _template_fallback(defect_label, confidence, user_desc, rules)
