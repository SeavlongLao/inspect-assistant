# 在 Dify 中搭建同款工作流

本文说明如何在 Dify 中搭建一个可视化工作流，通过 HTTP 调用本项目的 `/analyze` 接口并展示结果。

## 前置条件
把 `app.py` 部署起来（本地运行 `python3 app.py` 即可，默认监听 5000 端口），
Dify工作流通过 HTTP 请求节点调用这个服务，因此 Dify 所在的机器需要能访问该地址。

注意：`app.py` 默认以 Flask 调试模式运行，不要直接暴露到公网。

## 工作流节点设计

```
[开始] 
  输入变量：image（图片文件）、user_desc（文本）
   │
   ▼
[HTTP 请求节点] 
  POST http://<你的服务器IP>:5000/analyze
  form-data: image=图片, desc=user_desc
  → 拿到 JSON: defect_label_cn / confidence / matched_rules / advice
   │
   ▼
[代码节点 / 变量赋值节点]
  从上一步JSON中取出 advice、defect_label_cn、confidence，
  拼成一段展示文本
   │
   ▼
[结束]
  输出：拼接后的展示文本（作为对话回复返回给用户）
```

## 具体步骤
1. 新建一个"工作流"类型应用（不是"聊天助手"），命名如"拍照报修助手"
2. 开始节点添加两个输入变量：`image`（文件类型）、`user_desc`（文本类型，可选）
3. 添加一个"HTTP请求"节点，方法选 POST，URL填你的Flask服务地址+`/analyze`，
   Body选择 form-data，把 `image` 和 `desc` 分别映射到开始节点的两个变量
4. 添加一个"代码执行"节点（Python3），把HTTP请求节点返回的JSON字符串解析一下，
   取出需要展示的字段，拼成最终文案（格式可参考 `pipeline.py` 末尾的输出部分）
5. 结束节点里把代码节点的输出作为最终回复
6. 保存后点"运行"，上传一张 `data/val/` 里的示例图片测试

## 说明
- Dify 工作流只负责调用 `/analyze` 接口和展示结果，分类、检索和回复生成都在 Flask 服务中完成。
- 图像分类默认使用 ResNet18 迁移学习；无法下载预训练权重时，改用从零训练的小型 CNN。
- 客服回复默认由模板生成，尚未接入大语言模型，详见 `README.zh-CN.md`。
