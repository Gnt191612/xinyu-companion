# -*- coding: utf-8 -*-
"""实验七 v2：取消「是否检索」判断与「查询生成」，直接用问题检索。

动机（来自 v1 事后诊断）：
  · 97 道需检索题里只有 47 道真的检索 → 检索决策错
  · 已检索的 47 道里只有 3 道返回片段含答案 → 查询构造错
  · 20 道语料含答案但没被召回 → 召回排序不够

v2 改动（协议变更，须在报告中披露）：
  1. 一律检索（HotpotQA 全部需要外部证据）
  2. 查询直接用原问题，不经过 1B 生成单行子句
  3. Top-K 从 3 提到 5，并记录答案原文所在片段的名次（诊断用）
  4. 答案生成改为「给定资料直接作答，只输出最短答案」

评测口径与 v1 完全一致（使用同一 answer_scores，缺失计错，分母固定）。
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))

# 必须先导入本地CUDA运行时：它会把 CUDA兼容依赖 目录加入 sys.path，
# faiss/numpy/torch 等仅存在于该目录。
from 本地CUDA运行时 import LocalModel   # noqa: E402

import numpy as np            # noqa: E402
import faiss                  # noqa: E402
import torch                  # noqa: E402
from transformers import AutoModel, AutoTokenizer   # noqa: E402

from 准备工具 import answer_scores, final_text, read_rows   # noqa: E402

E7 = next((p for p in (ROOT / '实验七', Path(r'D:\Homework_Archive\实验七'))
           if (p / '准备' / '正式HotpotQA' / 'questions_100.jsonl').exists()), None)
if E7 is None:
    raise FileNotFoundError('未找到实验七资产（questions_100.jsonl）')
PREP = E7 / '准备'
OUT = ROOT / '实验七' / 'CUDA运行' / 'v2直接检索100题_20261101'
print('资产目录:', E7, flush=True)
TOP_K = 5
MAX_NEW = 96

ANSWER_PROMPT = (
    '根据下列资料回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
    '资料：\n{ctx}\n\n问题：{q}\n答案：'
)


def load_retriever():
    corpus = PREP / '独立Wiki语料' / 'wiki_documents.jsonl'
    folder = PREP / 'FAISS语义索引'
    state = json.loads((folder / '进度.json').read_text(encoding='utf-8'))
    if state.get('状态') != '索引完成':
        raise ValueError('索引未完成验收')
    if hashlib.sha256(corpus.read_bytes()).hexdigest() != state['语料SHA256']:
        raise ValueError('语料哈希与索引不一致')
    docs = [json.loads(l) for l in corpus.read_text(encoding='utf-8').splitlines() if l.strip()]
    index = faiss.deserialize_index(
        np.frombuffer((folder / 'wiki.faiss').read_bytes(), dtype=np.uint8).copy())
    if index.ntotal != len(docs):
        raise ValueError('索引与语料数量不符')
    model_dir = next(p for p in (ROOT / '共享资源/models/all-MiniLM-L6-v2',
                                  Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2'))
                     if p.exists())
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                     attn_implementation='sdpa').eval()
    torch.set_num_threads(8)
    return docs, index, tok, model


def search(index, tok, model, query, k=TOP_K):
    enc = tok([query], padding=True, truncation=True, max_length=256, return_tensors='pt')
    with torch.inference_mode():
        hid = model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1)
        pooled = (hid * mask).sum(1) / mask.sum(1).clamp(min=1)
        vec = torch.nn.functional.normalize(pooled, p=2, dim=1).float().numpy()
    scores, idx = index.search(vec, k)
    return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]


def build_ctx(docs, hits, max_chars=1800):
    parts = []
    for rank, (i, _) in enumerate(hits, 1):
        d = docs[i]
        title = d.get('title') or d.get('id') or ''
        text = (d.get('text') or '')[:600]
        parts.append(f'[{rank}] {title}: {text}')
    return '\n'.join(parts)[:max_chars]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = read_rows(PREP / '正式HotpotQA/questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA/gold_100.jsonl')}
    print(f'题目 {len(qs)}，gold {len(gold)}', flush=True)

    docs, index, tok, emb = load_retriever()
    print(f'语料 {len(docs)} 条，TopK={TOP_K}', flush=True)

    rt = LocalModel(size='1b')
    print('1B 模型就绪', flush=True)

    out_jsonl = OUT / '原始预测.jsonl'
    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)['sample_id'])
                except Exception:
                    pass
    todo = [q for q in qs if q['_id'] not in done]
    print(f'待跑 {len(todo)}', flush=True)

    with out_jsonl.open('a', encoding='utf-8') as fo:
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            hits = search(index, tok, emb, q['question'])
            ctx = build_ctx(docs, hits)
            prompt = ANSWER_PROMPT.format(ctx=ctx, q=q['question'])
            try:
                res = rt.generate(prompt, max_new_tokens=MAX_NEW)
                raw = res.get('raw_output') or ''
                try:
                    ans = final_text(raw)
                except Exception:
                    ans = raw.strip()
            except Exception as e:
                raw, ans = '', ''
                print(f'  !! {q["_id"]} {e}', flush=True)
            rec = {'sample_id': q['_id'], 'question': q['question'],
                   'prediction': ans, 'raw': raw[:600],
                   'top_ids': [h[0] for h in hits],
                   'top_scores': [round(h[1], 4) for h in hits],
                   '耗时秒': round(time.time() - t0, 2), '协议': 'v2直接检索'}
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fo.flush()
            if i % 10 == 0:
                print(f'  [{i}/{len(todo)}]', flush=True)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
    scores = [answer_scores(r['prediction'], gold[r['sample_id']]) for r in rows]
    n = len(qs)
    report = {
        '协议': 'v2 直接检索（取消检索决策与查询生成）',
        '题数': n, '成功数': sum(1 for r in rows if r['prediction']),
        'EM': round(sum(s[0] for s in scores) / n, 4),
        'F1': round(sum(s[1] for s in scores) / n, 4),
        '平均耗时秒': round(sum(r['耗时秒'] for r in rows) / len(rows), 2) if rows else 0,
        'TopK': TOP_K,
        '失败处理': '空预测计错，分母固定 100',
        '对比v1': {'v1_EM': 0.0, 'v1_F1': 0.025},
    }
    (OUT / '评测结果.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
