# -*- coding: utf-8 -*-
"""实验七 v2c：在 distractor 设置上做两处改进，与 v2b 对照。

改进点（相对 v2b）：
  1. 对官方给的 10 个候选段落按与问题的语义相似度重排，只取前 4 段
     （v2b 是原序截断，可能把 gold 段落截掉）
  2. 上下文上限从 2200 提到 3000 字符
  3. 提示词要求「答案必须是段落中的原文片段」，并对是非题给出指令

评测口径不变（answer_scores、空预测计错、分母 100）。
"""
import json
import re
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
from transformers import AutoModel, AutoTokenizer   # noqa: E402

E7 = next((p for p in (ROOT / '实验七', Path(r'D:\Homework_Archive\实验七'))
           if (p / '准备' / '正式HotpotQA' / 'questions_100.jsonl').exists()), None)
PREP = E7 / '准备'
OUT = ROOT / '实验七' / 'CUDA运行' / 'v2c_重排distractor_20261101'
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
MAX_NEW = 64
TOP_N = 4
MAX_CHARS = 3000

PROMPT = (
    '阅读下列段落，回答问题。\n'
    '要求：答案必须是段落中出现的原文片段；若问题为是非题，只回答 yes 或 no。\n'
    '只输出答案本身，不要解释。\n\n'
    '段落：\n{ctx}\n\n问题：{q}\n答案：'
)

YSEX = re.compile(r'\b(yes or no|is it|are they|does|did|was|were|which)\b', re.I)


def load_paragraphs():
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    need = set(q['_id'] for q in read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl'))
    out = {}
    for row in df.to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid not in need:
            continue
        c = row['context']
        titles = list(c['title'])
        sents = list(c['sentences'])
        paras = []
        for t, ss in zip(titles, sents):
            paras.append((str(t), ' '.join(str(x) for x in list(ss))))
        out[rid] = paras
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    paras = load_paragraphs()
    print(f'题目 {len(qs)}，段落 {len(paras)}', flush=True)

    emb_dir = next(p for p in (ROOT / '共享资源/models/all-MiniLM-L6-v2',
                               Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2'))
                   if p.exists())
    etok = AutoTokenizer.from_pretrained(emb_dir, local_files_only=True)
    emodel = AutoModel.from_pretrained(emb_dir, local_files_only=True,
                                      attn_implementation='sdpa').eval()
    torch.set_num_threads(8)

    def embed(texts):
        enc = etok(texts, padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.inference_mode():
            h = emodel(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()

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
            ps = paras.get(q['_id']) or []
            ctx = ''
            order = []
            if ps:
                qv = embed([q['question']])[0]
                pv = embed([f'{t} {s}' for t, s in ps])
                sims = pv @ qv
                order = list(np.argsort(-sims)[:TOP_N])
                ctx = '\n'.join(f'[{ps[j][0]}] {ps[j][1][:700]}' for j in order)[:MAX_CHARS]
            try:
                res = rt.generate(PROMPT.format(ctx=ctx, q=q['question']),
                                  max_new_tokens=MAX_NEW)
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
                                 '重排索引': [int(x) for x in order],
                                 '耗时秒': round(time.time() - t0, 2),
                                 '协议': 'v2c 重排distractor'}, ensure_ascii=False) + '\n')
            fo.flush()
            if i % 10 == 0:
                print(f'  [{i}/{len(todo)}]', flush=True)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(qs)
    scores = [answer_scores(r['prediction'], gold[r['sample_id']]) for r in rows]
    report = {
        '协议': 'v2c distractor + 段落重排(Top4)',
        '题数': n, '成功数': sum(1 for r in rows if r['prediction']),
        'EM': round(sum(s[0] for s in scores) / n, 4),
        'F1': round(sum(s[1] for s in scores) / n, 4),
        '平均耗时秒': round(sum(r['耗时秒'] for r in rows) / len(rows), 2) if rows else 0,
        '对比': {'v1_EM': 0.0, 'v1_F1': 0.025, 'v2b_EM': 0.18, 'v2b_F1': 0.2541},
    }
    (OUT / '评测结果.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
