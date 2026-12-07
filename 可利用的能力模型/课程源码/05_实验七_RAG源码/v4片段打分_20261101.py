# -*- coding: utf-8 -*-
"""实验七 v4：候选片段打分（span scoring）替代自由生成。

思路
----
  1B 自由生成答案很不稳定（v2b 只有 EM 18%，且常输出整句解释）。
  改为：从候选段落里抽取若干候选片段（实体、数字、短语），
  用模型给每个候选打分（该片段在给定上下文后的对数概率），取最高分。
  这样把「生成」变成「判别」，不再依赖模型的输出格式能力。

协议
  · 上下文：HotpotQA 官方 10 个候选段落（与 v2b 相同，保证可比）
  · 候选：从段落标题与正文中抽取 1~6 个词的片段，去重、限制数量
  · 打分：P(候选 | 问题 + 段落) 的平均 token 对数概率
  · 评测：answer_scores，空预测计错，分母固定 100
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import prepare_model   # noqa: E402
from 准备工具 import answer_scores, read_rows   # noqa: E402

import torch   # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
OUT = ROOT / '实验七' / 'CUDA运行' / 'v4_片段打分_20261101'
MAX_CTX = 1500
MAX_CAND = 40
N = 100

PROMPT = ('阅读下列段落，回答问题。只回答答案本身。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')


def extract_candidates(paras):
    """从标题和正文里抽取候选答案片段。"""
    cands = []
    for title, text in paras:
        if 1 <= len(title.split()) <= 6:
            cands.append(title.strip())
        # 数字+单位
        for m in re.finditer(r'\b\d[\d,\.]*\s?(?:km|mi|m|kg|years?|people|million|billion)?\b', text):
            s = m.group(0).strip(' ,.')
            if 1 <= len(s) <= 20:
                cands.append(s)
        # 首字母大写短语
        for m in re.finditer(r'\b([A-Z][a-zA-Z0-9\-\.\']+(?:\s+(?:of|the|and|de|van|von)?\s*[A-Z][a-zA-Z0-9\-\.\']+){0,4})', text):
            s = m.group(1).strip()
            if 1 <= len(s.split()) <= 6 and len(s) <= 60:
                cands.append(s)
    seen, out = set(), []
    for c in cands:
        k = c.lower()
        if k in seen or len(c) < 2:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= MAX_CAND:
            break
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    need = {q['_id'] for q in qs}
    ctxs = {}
    for row in pd.read_parquet(PARQUET).to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid not in need:
            continue
        c = row['context']
        ctxs[rid] = [(str(t), ' '.join(str(x) for x in list(ss)))
                     for t, ss in zip(list(c['title']), list(c['sentences']))]

    model_dir = prepare_model('1b')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True).to('cuda').eval()
    print('模型就绪', flush=True)

    out_rows = []
    t0 = time.time()
    for i, q in enumerate(qs, 1):
        paras = ctxs.get(q['_id']) or []
        ctx = '\n'.join(f'[{t}] {s[:350]}' for t, s in paras)[:MAX_CTX]
        prompt = PROMPT.format(ctx=ctx, q=q['question'])
        p_ids = tok.apply_chat_template([{'role': 'user', 'content': prompt}],
                                        tokenize=False, add_generation_prompt=True)
        base = tok(p_ids, return_tensors='pt').input_ids.to('cuda')

        cands = extract_candidates(paras)
        best, best_score = None, -1e9
        for c in cands:
            c_ids = tok(c, add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
            if c_ids.shape[1] == 0 or c_ids.shape[1] > 12:
                continue
            full = torch.cat([base, c_ids], dim=1)
            with torch.inference_mode():
                logits = model(input_ids=full).logits
            lp = torch.log_softmax(logits[0, base.shape[1] - 1:-1], dim=-1)
            score = float(lp.gather(1, c_ids[0].unsqueeze(1)).mean())
            if score > best_score:
                best_score, best = score, c
        pred = best or ''
        em, f1 = answer_scores(pred, gold[q['_id']])
        out_rows.append({'sample_id': q['_id'], 'question': q['question'],
                         'prediction': pred, 'gold': gold[q['_id']],
                         'score': round(best_score, 4), 'EM': em, 'F1': round(f1, 4),
                         '候选数': len(cands)})
        if i % 10 == 0:
            print(f'  [{i}/{N}] 用时 {time.time()-t0:.0f}s', flush=True)

    n = len(out_rows)
    em = sum(r['EM'] for r in out_rows) / n
    f1 = sum(r['F1'] for r in out_rows) / n
    report = {'协议': 'v4 候选片段打分（distractor 段落）',
              '题数': n, 'EM': round(em, 4), 'F1': round(f1, 4),
              '平均候选数': round(sum(r['候选数'] for r in out_rows) / n, 1),
              '耗时秒': round(time.time() - t0, 1),
              '对比': {'v2b_EM': 0.18, 'v2b_F1': 0.2541, 'v1_EM': 0.0, 'v1_F1': 0.025}}
    (OUT / '评测结果.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    (OUT / '逐题.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in out_rows), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
