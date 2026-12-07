# -*- coding: utf-8 -*-
"""实验七：few-shot 提示词探针（3 示例），20 题小样本。

说明：本机没有 HotpotQA 训练集，示例只能取自 validation 中**不属于本次评测 100 题**的条目，
属于可接受的折中做法，报告中须披露。示例只给「问题→答案」，不提供候选段落，
避免把答案所在段落直接泄漏给模型。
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

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
N = 20
FEWSHOT_N = 3


def main():
    import pandas as pd
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    all_q = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold100 = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    eval_ids = {q['_id'] for q in all_q}

    df = pd.read_parquet(PARQUET)
    pool, ctxs = [], {}
    for row in df.to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid in eval_ids:
            c = row['context']
            ctxs[rid] = [(str(t), ' '.join(str(x) for x in list(ss)))
                         for t, ss in zip(list(c['title']), list(c['sentences']))]
        else:
            pool.append((row['question'], row['answer']))

    # 取 3 个短答案的示例作 few-shot
    shots = [(q, a) for q, a in pool if 1 <= len(a.split()) <= 3][:FEWSHOT_N]
    demo = '\n'.join(f'问题：{q}\n答案：{a}' for q, a in shots)
    print('few-shot 示例:', [(a) for _, a in shots], flush=True)

    PROMPT_FS = ('阅读下列段落回答问题，只输出最短答案。\n\n'
                 '示例：\n' + demo + '\n\n'
                 '段落：\n{ctx}\n\n问题：{q}\n答案：')
    PROMPT_ZS = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
                 '段落：\n{ctx}\n\n问题：{q}\n答案：')

    rt = LocalModel(size='1b')
    print('模型就绪', flush=True)

    results = {}
    for name, tpl in (('zero-shot', PROMPT_ZS), ('3-shot', PROMPT_FS)):
        em_c = 0
        f1_s = 0.0
        t0 = time.time()
        samples = []
        for q in qs:
            paras = ctxs.get(q['_id']) or []
            ctx = '\n'.join(f'[{t}] {s[:400]}' for t, s in paras)[:2000]
            res = rt.generate(tpl.format(ctx=ctx, q=q['question']), max_new_tokens=48)
            raw = res.get('raw_output') or ''
            try:
                ans = final_text(raw)
            except Exception:
                ans = raw.strip()
            em, f1 = answer_scores(ans, gold100[q['_id']])
            em_c += int(em)
            f1_s += f1
            if len(samples) < 3:
                samples.append({'pred': ans[:40], 'gold': str(gold100[q['_id']])[:30]})
        results[name] = {'EM': round(em_c / len(qs), 3), 'F1': round(f1_s / len(qs), 4),
                         '耗时秒': round(time.time() - t0, 1), '样例': samples}
        print(f'{name}: EM={results[name]["EM"]} F1={results[name]["F1"]}', flush=True)
        for s in samples:
            print(f"    pred={s['pred']!r} gold={s['gold']!r}", flush=True)

    (ROOT / '实验七' / 'fewshot探针.json').write_text(
        json.dumps({'shots': [a for _, a in shots], 'results': results},
                   ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 实验七/fewshot探针.json')


if __name__ == '__main__':
    main()
