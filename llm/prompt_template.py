def build_prompt(defect_label: str, confidence: float, user_desc: str, rules: list) -> str:
    rules_text = "\n".join(
        f"- 【{r['title']}】{r['content']}" for r in rules
    )
    prompt = f"""你是一名电商平台的智能售后客服助手。请根据以下信息，用简洁、友好的语气给用户写一段处理建议。

【图像识别结果】问题类型：{defect_label}（模型置信度 {confidence:.0%}）
【用户描述】{user_desc}
【可参考的处理规则】
{rules_text}

请输出：
1. 一句话说明判断的问题类型
2. 依据参考规则给出的具体处理方案（是否支持退换货、时效、补偿等）
3. 简短的致歉/安抚话语

请直接输出给用户看的客服话术，不要输出多余的解释。"""
    return prompt
