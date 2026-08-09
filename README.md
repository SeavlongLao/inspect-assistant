# 拍照报修 / 售后判定助手

单人版"创新应用综合实训"大作业，把四天课程内容串成一条完整的应用链路：

```
用户拍照 + 一句话描述
      │
      ▼
【Day1 深度学习】CNN图像分类 —— 识别问题类型（划痕/裂痕/污渍/缺件/正常）
      │
      ▼
【Day4 RAG】规则库检索 —— 用TF-IDF+jieba分词检索最相关的售后处理规则
      │
      ▼
【Day3 大模型】生成客服建议 —— 把识别结果+检索规则拼成话术（默认模板生成，可插拔真实Qwen）
      │
      ▼
【Day4 Dify】封装成可视化工作流 —— 产品化演示界面
```

已经完整跑通并测试过，可以直接演示。

## 目录结构

```
inspect-assistant/
├── data/
│   ├── gen_demo_data.py      # 生成演示用合成图片（真实使用请替换成你自己拍的照片）
│   ├── train/<类别>/         # 训练图片
│   └── val/<类别>/           # 验证图片
├── model/
│   ├── model.py              # ResNet18迁移学习（默认）+ 从零训练CNN（无网络时自动兜底）
│   ├── dataset.py            # 图片数据集加载 + 训练时数据增强
│   ├── train.py              # 训练脚本（含类别加权，缓解样本不均衡）
│   └── infer.py              # 单张图片推理
├── import_mvtec.py            # 把下载的MVTec AD数据集整理成本项目需要的目录结构
├── rag/
│   ├── policies.json         # 售后处理规则库（8条，可自行增删改）
│   └── retriever.py          # TF-IDF+jieba检索
├── llm/
│   ├── prompt_template.py    # 提示词模板
│   └── generator.py          # 生成模块（默认模板，可切换真实Qwen）
├── pipeline.py                # 串联三大模块的主流程
├── app.py                     # Flask后端API
├── static/index.html          # 演示网页（上传图片+描述，展示结果）
└── DIFY_WORKFLOW.md            # 如何在Dify里搭建同款可视化工作流
```

## 如何运行

### 1. 安装依赖
```bash
pip install torch torchvision flask pillow scikit-learn jieba --break-system-packages
```

### 2. 生成/替换数据
默认已经生成了合成演示图片。**真实提交作业前强烈建议**用真实照片替换，有两种来源：

**方式A：自己拍照片**
用手机拍20-30张真实物品照片（正常的、有划痕的、有污渍的...），
按现有的文件夹结构放进 `data/train/<类别名>/` 和 `data/val/<类别名>/`，
类别文件夹名字要和 `data/gen_demo_data.py` 里的 `CATEGORIES` 保持一致（或者你可以自己改类别名，
比如换成你熟悉的场景，如"手机壳/水杯/书本"等实物）。

**方式B：用公开数据集（推荐，省去拍照和标注的时间）**
用工业缺陷检测的经典公开数据集 MVTec AD（阿里云天池镜像：
https://tianchi.aliyun.com/dataset/146416 ，CC BY-NC-SA协议，非商业教育用途免费），
下载后选一个物体类别（推荐capsule或bottle），跑：
```bash
python3 import_mvtec.py /path/to/mvtec/capsule
```
会自动整理成本项目需要的目录结构。注意MVTec的类别名字（比如`poke`、`squeeze`、
`faulty_imprint`）和本项目默认的`scratch`/`stain`/`missing_part`不完全一样，
换了类别名字后记得同步更新 `rag/policies.json` 的规则内容和 `pipeline.py` 里的
`LABEL_CN` 字典，让规则文案和显示名称对上。

### 3. 训练模型
```bash
cd model && python3 train.py
```
会在 `model/checkpoint.pt` 生成模型文件。

**如果细分类别（crack/scratch/poke...）每类真实照片只有十几张，精细分类效果不理想**，
可以换成二分类模式（正常 vs 异常，具体问题类型交给用户描述+RAG判断，
数据量需求低得多，也更贴合真实客服场景）：
```bash
# 项目根目录下先合并数据
python3 merge_to_binary.py

# 再用二分类模式训练（会生成独立的 checkpoint_binary.pt，不影响细分类模型）
cd model
python3 train.py binary
```
跑 `pipeline.py` / 网页演示时，在命令行参数或网页下拉框里选"二分类"模式即可切换。

**用K折交叉验证得到更可信的准确率（推荐用于答辩报告里的数字）：**
真实照片数据量小时，单次train/val划分测出的准确率会因为验证集只有几张图片而波动很大。
用交叉验证会更可信：
```bash
cd model
python3 cross_validate.py            # 默认: fine模式(细分类别), 5折
python3 cross_validate.py binary     # 二分类模式, 5折
python3 cross_validate.py binary 10  # 二分类模式, 10折
```
会输出每一折的准确率，以及最后的"均值 ± 标准差"，这个区间可以直接写进报告/答辩PPT，
比单次的准确率数字更站得住脚（也能体现你考虑到了小样本评估的可靠性问题）。
注意：这个脚本只用来评估，不会生成部署用的模型文件——正式演示用的模型还是用
`train.py` 训练（拿全部train+val数据训练一次，数据用得更充分）。

**关于模型和真实数据的说明：**
- 默认用**ResNet18迁移学习**（第一次跑会自动联网下载ImageNet预训练权重，几十MB，需要联网），
  只微调最后一层卷积块+分类头，真实照片数据量小（几十张）也能训练出不错的效果，
  比从零训练的CNN更适合真实场景。
- 如果你的类别之间样本数量差很多（比如normal有200张，其他类别只有20张），
  `train.py` 已经自动做了**类别加权**处理，不需要你手动调整，训练时会打印出每个类别的权重。
- 如果某次运行环境没有网络（比如换了台电脑离线跑），代码会自动打印提示并**回退到从零训练的CNN**，
  保证不会直接报错崩溃，但效果会打折扣——正式训练/答辩前建议确保有网络能下载预训练权重。

### 4. 命令行测试
```bash
cd /path/to/inspect-assistant
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗"
# 二分类模式（如果用了merge_to_binary.py + train.py binary）：
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗" binary
```

### 5. 启动网页演示
```bash
python3 app.py
```
浏览器打开 `http://127.0.0.1:5000`，上传图片+填写描述即可看到完整效果。

### 6. Dify可视化封装
参见 `DIFY_WORKFLOW.md`。

## 如果想让LLM部分更"真实"（可选，加分项）
`llm/generator.py` 里默认 `USE_REAL_LLM = False`，用模板拼接保证任何环境都能离线跑通演示。
如果你的电脑/服务器能联网下载模型（Day3课件用的是Qwen系列），可以：
1. `pip install transformers accelerate`
2. 把 `USE_REAL_LLM` 改成 `True`
3. 按 `generator.py` 里 `_call_real_qwen` 函数的注释，把注释掉的代码取消注释即可

代码结构已经把"要不要接真实大模型"这件事解耦成一个开关，接入过程不需要改动其他任何文件。

## 关于工作量说明（用于答辩/说明文档里写"个人贡献"）
- 图像分类：完整实现了数据加载、CNN结构设计、训练循环、推理接口
- RAG检索：设计了规则知识库结构，实现了中文分词+TF-IDF检索
- LLM生成：设计了提示词模板和可插拔的生成接口
- 工程整合：用Flask把三个模块串联成一个可通过网页/API调用的完整服务
- 产品化：封装成Dify可视化工作流，模拟真实产品形态

## 已知局限（如实说明，不影响演示效果）
- 演示数据是程序生成的合成图片，用于验证整条链路可运行；真实分类效果取决于你替换的真实照片质量和数量
- LLM生成默认是模板拼接，不是真实大模型调用（原因和切换方法见上文），但提示词工程和接口设计是完整的
- RAG检索用的是TF-IDF而非真实embedding模型，因为在无网络环境下无法下载embedding模型权重；
  本地有网络环境时可以按 `rag/retriever.py` 里的注释换成真正的向量检索
