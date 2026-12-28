# 拍照报修 / 售后判定助手

[English](README.md)

面向电商售后场景的原型应用。用户上传一张商品照片，并用一句话描述问题，系统会识别外观缺陷、检索适用的售后规则，并生成一段客服回复。

本项目为个人课程项目，把图像分类、规则检索和回复生成串联成一个完整的小型 Web 应用。

## 工作流程

```
照片 + 一句话描述
        │
        ▼
1. 图像分类    微调 ResNet18，识别缺陷类别
        │
        ▼
2. 规则检索    jieba 分词 + TF-IDF，检索 11 条售后规则
        │
        ▼
3. 回复生成    将识别结果和最相关的规则填入回复模板
        │
        ▼
网页 / JSON API    Flask
```

**图像分类。** 模型使用 ImageNet 预训练权重，只训练最后一个卷积块和分类头，适合小数据集。损失函数按类别加权，以应对样本不均衡。如果无法下载预训练权重，会自动改用从零训练的小型 CNN。

支持两种模式：

| 模式 | 图像模型的输出 | 适用情况 |
|---|---|---|
| `fine` | 具体类别：正常、划痕、裂痕、污渍、缺件 | 每类缺陷都有足够的照片 |
| `binary` | 正常或异常，再根据用户描述判断可能的问题类型 | 每类缺陷的照片较少 |

在 `binary` 模式下，如果照片看起来正常，但描述明显指向某种缺陷，系统会提示图文不一致，并建议补充更清晰的照片。

**规则检索。** 规则保存在 `rag/policies.json` 中，修改规则不需要改代码。

**回复生成。** 默认使用固定模板生成回复，不调用大语言模型，因此演示可以离线运行，输出也稳定。大模型所用的提示词已经写好，`llm/generator.py` 中也预留了开关和接入本地 Qwen 模型的示例代码，但实际接入尚未完成。

## 快速开始

以下命令均在项目根目录运行。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成合成演示图片（每类 60 张训练、15 张验证）
python3 data/gen_demo_data.py

# 3. 训练分类模型（首次运行会下载 ResNet18 权重）
python3 model/train.py

# 4. 启动网页演示，然后打开 http://127.0.0.1:5000
python3 app.py
```

网页服务以 Flask 调试模式运行，仅供本地使用。

也可以用命令行测试：

```bash
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗"
```

### 二分类模式

```bash
python3 merge_to_binary.py
python3 model/train.py binary
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗" binary
```

网页中也可以通过下拉菜单切换模式。

### API

`POST /analyze`，表单字段为 `image`（必填）、`desc` 和 `mode`（`fine` 或 `binary`）。返回的 JSON 包含 `defect_label`、`defect_label_cn`、`confidence`、`matched_rules` 和 `advice`。

## 使用真实照片

合成图片只用于验证整个流程能否运行。要得到有意义的结果，需要用真实照片训练：

- **自己拍摄：** 将照片放入 `data/train/<类别>/` 和 `data/val/<类别>/`。
- **MVTec AD：** 公开的工业缺陷检测数据集，仅限非商业用途（[天池镜像](https://tianchi.aliyun.com/dataset/146416)）。先删除 `data/train/` 和 `data/val/` 中的合成图片，再导入一个类别：

  ```bash
  python3 import_mvtec.py /path/to/mvtec/capsule
  ```

如果类别名称有变化，需要同步更新 `pipeline.py` 中的 `LABEL_CN` 和 `rag/policies.json` 中的规则。

## 模型评估

数据量较小时，单次划分得到的准确率波动很大。因此项目提供了分层 K 折交叉验证，输出准确率的均值和标准差：

```bash
python3 model/cross_validate.py             # fine 模式，5 折
python3 model/cross_validate.py binary 10   # binary 模式，10 折
```

## 局限与后续改进

- **数据：** 演示使用合成图片，其准确率不能代表真实商品上的效果。下一步是用真实照片训练和评估。
- **生成：** 目前使用模板回复。下一步是接入 Qwen 模型。
- **检索：** TF-IDF 匹配的是词语而不是语义。改用向量检索可以更好地处理不同的表达方式。

## 目录结构

```
├── app.py                  Flask 服务和 API
├── pipeline.py             串联分类、检索和生成
├── import_mvtec.py         将 MVTec AD 的一个类别整理成本项目的目录结构
├── merge_to_binary.py      生成正常/异常二分类数据
├── data/gen_demo_data.py   生成合成演示图片
├── model/                  模型、数据集、训练、推理、交叉验证
├── rag/                    售后规则和检索
├── llm/                    提示词模板和回复生成
├── static/index.html       网页
└── DIFY_WORKFLOW.md        在 Dify 工作流中调用本项目 API 的说明
```
