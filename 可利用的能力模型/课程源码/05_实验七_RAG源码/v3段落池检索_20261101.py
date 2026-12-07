# -*- coding: utf-8 -*-
"""实验七 v3：真实检索版 —— 从 HotpotQA 官方段落池（约 7 万段）中检索 Top-K。

设置说明（须在报告披露）：
  · 语料池 = HotpotQA validation 全部 7405 题的 10 个候选段落，去重后约 6 万段
  · 对每题用「原问题」做向量检索，取 Top-5 段落作为上下文
  · 与 v2b 的区别：v2b 是直接给 10 段（reader-only），v3 必须在 6 万段里自己找
  · 与 v2a 的区别：v2a 用自建 Wiki 语料，覆盖不足（10 题只有 4 题答案在语料中）

这样既保留了真实检索环节，又排除了「语料缺页」这个外部混淆因素。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import LocalModel   # noqa: E402
from 准备工具 import answer_scores, final_text, read_rows   # noqa: E402

import numpy as np   # noqa: E402
import torch         # noqa: E402
import faiss          # noqa: E402
from transformers import AutoModel, AutoTokenizer   # noqa: E402

E7 = next((p for p in (ROOT / '实验七', Path(r'D:\Homework_Archive\实验七'))
           if (p / '准备' / '正式HotpotQA' / 'questions_100.jsonl').exists()), None)
PREP = E7 / '准备'
OUT = ROOT / '实验七' / 'CUDA运行' / 'v3_段落池检索_20261101'
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
TOP_K = 5
MAX_NEW = 64
MAX_CHARS = 3000
EMB_BATCH = 256

PROMPT = (
    '阅读下列段落，回答问题。\n'
    '要求：答案必须是段落中出现的原文片段；若问题为是非题，只回答 yes 或 no。\n'
    '只输出答案本身，不要解释。\n\n'
    '段落：\n{ctx}\n\n问题：{q}\n答案：'
)


def build_pool():
    """从官方段落池构建去重语料，并保存索引以便复跑。"""
    import pandas as pd
    cache_paras = OUT / '段落池.jsonl'
    cache_index = OUT / '段落池.faiss'
    cache_vec = OUT / '段落池向量.npy'
    if cache_paras.exists() and cache_index.exists():
        paras = [json.loads(l) for l in cache_paras.read_text(encoding='utf-8').splitlines()]
        index = faiss.deserialize_index(
            np.frombuffer(cache_index.read_bytes(), dtype=np.uint8).copy())
        print(f'复用段落池 {len(paras)} 条', flush=True)
        return paras, index

    df = pd.read_parquet(PARQUET)
    seen = set()
    paras = []
    for row in df.to_dict('records'):
        c = row['context']
        for t, ss in zip(list(c['title']), list(c['sentences'])):
            title = str(t)
            text = ' '.join(str(x) for x in list(ss))
            key = (title, text[:200])
            if key in seen:
                continue
            seen.add(key)
            paras.append({'title': title, 'text': text})
    print(f'段落池 {len(paras)} 条（已去重）', flush=True)
    with cache_paras.open('w', encoding='utf-8') as f:
        for p in paras:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')

    emb_dir = next(p for p in (ROOT / '共享资源/models/all-MiniLM-L6-v2',
                               Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2'))
                   if p.exists())
    tok = AutoTokenizer.from_pretrained(emb_dir, local_files_only=True)
    model = AutoModel.from_pretrained(emb_dir, local_files_only=True,
                                     attn_implementation='sdpa').eval()
    torch.set_num_threads(8)

    vecs = []
    t0 = time.time()
    for i in range(0, len(paras), EMB_BATCH):
        batch = [f"{p['title']} {p['text']}" for p in paras[i:i + EMB_BATCH]]
        enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.inference_mode():
            h = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(pooled, p=2, dim=1).float().numpy()
        vecs.append(v)
        if (i // EMB_BATCH) % 20 == 0:
            done = i + len(batch)
            print(f'  向量化 {done}/{len(paras)}  用时 {time.time()-t0:.0f}s', flush=True)
    mat = np.vstack(vecs).astype('float32')
    np.save(cache_vec, mat)
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    cache_index.write_bytes(faiss.serialize_index(index).tobytes())
    print(f'索引完成，共 {index.ntotal} 条', flush=True)
    return paras, index


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    paras, index = build_pool()

    emb_dir = next(p for p in (ROOT / '共享资源/models/all-MiniLM-L6-v2',
                               Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2'))
                   if p.exists())
    etok = AutoTokenizer.from_pretrained(emb_dir, local_files_only=True)
    emodel = AutoModel.from_pretrained(emb_dir, local_files_only=True,
                                      attn_implementation='sdpa').eval()

    def embed_one(text):
        enc = etok([text], padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.inference_mode():
            h = emodel(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, p=2, dim=1).float().numpy()

    rt = LocalModel(size='1b')
    print('1B 就绪', flush=True)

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
            vec = embed_one(q['question'])
            D, I = index.search(vec, TOP_K)
            hits = [int(x) for x in I[0] if x >= 0]
            ctx = '\n'.join(f"[{paras[j]['title']}] {paras[j]['text'][:700]}" for j in hits)[:MAX_CHARS]
            try:
                res = rt.generate(PROMPT.format(ctx=ctx, q=q['question']), max_new_tokens=MAX_NEW)
                raw = res.get('raw_output') or ''
                try:
                    ans = final_text(raw)
                except Exception:
                    ans = raw.strip()
            except Exception as e:
                raw, ans = '', ''
                print(f'  !! {q["_id"]} {e}', flush=True)
            fo.write(json.dumps({'sample_id': q['_id'], 'question': q['question'],
                                 'prediction': ans, 'raw': raw[:600],
                                 'top_titles': [paras[j]['title'] for j in hits],
                                 '耗时秒': round(time.time() - t0, 2),
                                 '协议': 'v3 段落池检索'}, ensure_ascii=False) + '\n')
            fo.flush()
            if i % 10 == 0:
                print(f'  [{i}/{len(todo)}]', flush=True)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(qs)
    scores = [answer_scores(r['prediction'], gold[r['sample_id']]) for r in rows]
    report = {
        '协议': 'v3 真实检索（HotpotQA 官方段落池，约 6 万段，Top5）',
        '题数': n, '成功数': sum(1 for r in rows if r['prediction']),
        'EM': round(sum(s[0] for s in scores) / n, 4),
        'F1': round(sum(s[1] for s in scores) / n, 4),
        '平均耗时秒': round(sum(r['耗时秒'] for r in rows) / len(rows), 2) if rows else 0,
        '语料池条数': len(paras),
        '对比': {'v1_EM': 0.0, 'v1_F1': 0.025, 'v2b_EM': 0.18, 'v2b_F1': 0.2541,
                 'v2c_EM': 0.09, 'v2c_F1': 0.2192},
    }
    (OUT / '评测结果.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
