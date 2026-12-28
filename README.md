# Inspect Assistant (拍照报修 / 售后判定助手)

[中文说明](README.zh-CN.md)

A prototype after-sales assistant for online shops. A customer uploads a photo of a product and describes the problem in one sentence. The app classifies the visible defect, finds the after-sales rules that apply, and drafts a customer-service reply in Chinese.

This is an individual course project. It connects image classification, rule retrieval and reply generation in one small web application.

## How it works

```
Photo + short description
        │
        ▼
1. Image classification    ResNet18, fine-tuned on defect categories
        │
        ▼
2. Rule retrieval          jieba word segmentation + TF-IDF over 11 after-sales rules
        │
        ▼
3. Reply generation        fills a reply template with the result and the best-matching rule
        │
        ▼
Web page / JSON API        Flask
```

**Classification.** The model starts from ImageNet weights, and only the last convolutional block and the classification head are trained, which suits small datasets. The loss is weighted by class to handle uneven sample counts. If the pretrained weights cannot be downloaded, training falls back to a small CNN trained from scratch.

There are two modes:

| Mode | What the image model predicts | When to use it |
|---|---|---|
| `fine` | The defect type: normal, scratch, crack, stain or missing part | Enough photos of every defect type |
| `binary` | Normal or defective; the customer's description then determines the likely defect type | Few photos per defect type |

In `binary` mode, if the photo looks normal but the description clearly points to a defect, the app flags the mismatch and asks for a clearer photo.

**Retrieval.** The rules are stored in `rag/policies.json` and can be edited without changing any code.

**Generation.** By default, replies come from a fixed template, not a language model, so the demo runs offline and gives predictable output. The prompt for a language model is written, and `llm/generator.py` has a switch and an outline for connecting a local Qwen model. That connection is not implemented yet.

## Quick start

Run these commands from the project root.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic demo images (60 training and 15 validation images per class)
python3 data/gen_demo_data.py

# 3. Train the classifier (downloads the ResNet18 weights on the first run)
python3 model/train.py

# 4. Start the web demo, then open http://127.0.0.1:5000
python3 app.py
```

The web server runs in Flask debug mode and is meant for local use only.

To test from the command line instead of the browser:

```bash
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗"
```

### Binary mode

```bash
python3 merge_to_binary.py
python3 model/train.py binary
python3 pipeline.py data/val/crack/crack_000.png "东西到手就有裂痕，能换货吗" binary
```

The web page has a menu for switching between the two modes.

### API

`POST /analyze` with form data: `image` (required), `desc`, and `mode` (`fine` or `binary`). The JSON response contains `defect_label`, `defect_label_cn`, `confidence`, `matched_rules` and `advice`.

## Using real photos

The synthetic images only check that the whole pipeline runs. For meaningful results, train on real photos in one of two ways:

- **Your own photos:** place them in `data/train/<class>/` and `data/val/<class>/`.
- **MVTec AD:** a public industrial defect dataset, licensed for non-commercial use ([Tianchi mirror](https://tianchi.aliyun.com/dataset/146416)). Delete the synthetic images in `data/train/` and `data/val/`, then import one category:

  ```bash
  python3 import_mvtec.py /path/to/mvtec/capsule
  ```

If the class names change, update `LABEL_CN` in `pipeline.py` and the rules in `rag/policies.json`.

## Evaluation

On a small dataset, accuracy from a single train/validation split varies a lot. The project therefore includes stratified k-fold cross-validation, which reports the mean and standard deviation:

```bash
python3 model/cross_validate.py             # fine mode, 5 folds
python3 model/cross_validate.py binary 10   # binary mode, 10 folds
```

## Limitations and next steps

- **Data:** the demo uses synthetic images, so its accuracy says nothing about real products. The next step is to train and evaluate on real photos.
- **Generation:** replies are template-based. The next step is to connect the Qwen model.
- **Retrieval:** TF-IDF matches words, not meaning. Embedding-based search would handle differently worded descriptions better.

## Project structure

```
├── app.py                  Flask server and API
├── pipeline.py             Connects classification, retrieval and generation
├── import_mvtec.py         Converts an MVTec AD category to this project's layout
├── merge_to_binary.py      Builds the normal/defective dataset
├── data/gen_demo_data.py   Generates the synthetic demo images
├── model/                  Model, dataset, training, inference, cross-validation
├── rag/                    After-sales rules and retrieval
├── llm/                    Prompt template and reply generation
├── static/index.html       Web page
└── DIFY_WORKFLOW.md        Guide to calling the API from a Dify workflow (Chinese)
```
