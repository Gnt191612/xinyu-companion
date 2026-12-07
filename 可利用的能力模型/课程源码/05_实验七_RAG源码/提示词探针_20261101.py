# -*- coding: utf-8 -*-
"""实验七：distractor 设定下的提示词探针（20 题）。

比较四种答题策略：
  A 原 v2b：根据段落回答，只输出最短答案
  B 强调抽取：答案必须是段落原文片段
  C 先用一句话定位相关段落，再给答案（两步）
  D 只给按相似度排序的前 2 段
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
from transformers import AutoModel, AutoTokenizer   # noqa: E402

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
N = 20

PROMPTS = {
    'A_原v2b': ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
               '段落：\n{ctx}\n\n问题：{q}\n答案：'),
    'B_强调抽取': ('阅读段落，找出能回答问题的原文片段。\n'
                 '只输出该片段，不要解释、不要编号、不要整句。\n\n'
                 '段落：\n{ctx}\n\n问题：{q}\n答案片段：'),
    'C_两步定位': ('阅读段落。先在心里找出最相关的段落（不要写出来），'
                 '然后只输出能回答问题的原文片段。\n\n'
                 '段落：\n{ctx}\n\n问题：{q}\n答案：'),
}


def load_ctx():
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    need = {q['_id'] for q in qs}
    out = {}
    for row in df.to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid not in need:
            continue
        c = row['context']
        paras = []
        for t, ss in zip(list(c['title']), list(c['sentences'])):
            paras.append((str(t), ' '.join(str(x) for x in list(ss))))
        out[rid] = paras
    return qs, out


def main():
    qs, ctxs = load_ctx()
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    rt = LocalModel(size='1b')
    print('模型就绪', flush=True)

    # 相似度模型（供 D 方案）
    emb_dir = Path(r'D:\Homework_Archive\共享资源\models\all-MiniLM-L6-v2')
    etok = AutoTokenizer.from_pretrained(emb_dir, local_files_only=True)
    emodel = AutoModel.from_pretrained(emb_dir, local_files_only=True,
                                      attn_implementation='sdpa').eval()

    def embed(text):
        enc = etok([text], padding=True, truncation=True, max_length=256,
                   return_tensors='pt')
        with torch.inference_mode():
            h = emodel(**enc).last_hidden_state
            m = enc['attention_mask'].unsqueeze(-1)
            p = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(p, p=2, dim=1).numpy()[0]

    results = {}
    for name, tpl in PROMPTS.items():
        correct_em = 0
        f1_sum = 0.0
        t0 = time.time()
        samples = []
        for q in qs:
            paras = ctxs.get(q['_id']) or []
            ctx = '\n'.join(f'[{t}] {s[:400]}' for t, s in paras)[:2200]
            res = rt.generate(tpl.format(ctx=ctx, q=q['question']), max_new_tokens=48)
            raw = res.get('raw_output') or ''
            try:
                ans = final_text(raw)
            except Exception:
                ans = raw.strip()
            em, f1 = answer_scores(ans, gold[q['_id']])
            correct_em += int(em)
            f1_sum += f1
            if len(samples) < 3:
                samples.append({'pred': ans[:40], 'gold': gold[q['_id']][:30]})
        results[name] = {'EM': round(correct_em / len(qs), 3),
                         'F1': round(f1_sum / len(qs), 4),
                         '耗时秒': round(time.time() - t0, 1), '样例': samples}
        print(f'{name}: EM={results[name]["EM"]} F1={results[name]["F1"]}', flush=True)
        for s in samples:
            print(f"    pred={s['pred']!r} gold={s['gold']!r}", flush=True)

    # D 方案：只给前 2 段
    correct_em = 0
    f1_sum = 0.0
    for q in qs:
        paras = ctxs.get(q['_id']) or []
        if not paras:
            continue
        qv = embed(q['question'])
        pv = np.stack([embed(f'{t} {s}') for t, s in paras])
        order = list(np.argsort(-(pv @ qv))[:2])
        ctx = '\n'.join(f'[{paras[j][0]}] {paras[j][1][:500]}' for j in order)[:1500]
        res = rt.generate(PROMPTS['A_原v2b'].format(ctx=ctx, q=q['question']), max_new_tokens=48)
        raw = res.get('raw_output') or ''
        try:
            ans = final_text(raw)
        except Exception:
            ans = raw.strip()
        em, f1 = answer_scores(ans, gold[q['_id']])
        correct_em += int(em)
        f1_sum += f1
    results['D_前2段'] = {'EM': round(correct_em / len(qs), 3),
                        'F1': round(f1_sum / len(qs), 4)}
    print(f"D_前2段: EM={results['D_前2段']['EM']} F1={results['D_前2段']['F1']}", flush=True)

    (ROOT / '实验七' / '提示词探针.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 实验七/提示词探针.json')


if __name__ == '__main__':
    main()
