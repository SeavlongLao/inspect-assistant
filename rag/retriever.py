"""
简化版RAG检索模块。

这里用 TF-IDF + 余弦相似度 做检索，完全离线可运行，不依赖下载任何
embedding模型，适合课程演示环境。

如果你在自己电脑上跑（有网络下载权限），想更贴近Day4课件里
"基于LangChain的RAG实践"，可以把这个模块换成：
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
用真正的语义向量检索替换掉TF-IDF，接口（retrieve函数的输入输出）保持一致即可，
不影响pipeline.py里其他部分的调用方式。
"""
import os
import json
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
POLICIES_PATH = os.path.join(HERE, "policies.json")

_vectorizer = None
_matrix = None
_policies = None


def _tokenize(text: str) -> str:
    # sklearn的TfidfVectorizer默认按空格/正则分词，中文没有空格分词效果很差，
    # 这里先用jieba分好词，再交给TfidfVectorizer统计
    return " ".join(jieba.lcut(text))


def _load():
    global _vectorizer, _matrix, _policies
    if _policies is None:
        with open(POLICIES_PATH, "r", encoding="utf-8") as f:
            _policies = json.load(f)
        corpus = [_tokenize(p["title"] + " " + p["content"]) for p in _policies]
        _vectorizer = TfidfVectorizer()
        _matrix = _vectorizer.fit_transform(corpus)
    return _vectorizer, _matrix, _policies


def retrieve(query: str, top_k: int = 2):
    """返回与query最相关的top_k条规则（含相似度分数）"""
    vectorizer, matrix, policies = _load()
    q_vec = vectorizer.transform([_tokenize(query)])
    sims = cosine_similarity(q_vec, matrix)[0]
    ranked_idx = sims.argsort()[::-1][:top_k]
    return [
        {**policies[i], "score": float(sims[i])}
        for i in ranked_idx
    ]


if __name__ == "__main__":
    results = retrieve("商品有裂痕能不能换货")
    for r in results:
        print(f"[{r['id']}] {r['title']} (score={r['score']:.2f})")
        print("  ", r["content"])
