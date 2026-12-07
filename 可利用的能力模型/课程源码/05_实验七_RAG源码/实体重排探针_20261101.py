# -*- coding: utf-8 -*-
"""实验七：按「问句与段落标题的实体重叠」重排段落（与语义重排不同的启发式）。

HotpotQA 的问题通常直接提到实体名（如 Adventist World、A12），
因此标题与问句共享词越多，越可能是需要的那一段。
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

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
N = 20
TOPK = [0, 4]  # 0 表示不重排（原序全部）

PROMPT = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')

STOP = set('the a an of in on at to for is are was were which what who whom whose how '
           'why did does do both and or more than from by with as that this these those'.split())


def tokens(s):
    return [t for t in re.findall(r'[a-z0-9]+', (s or '').lower()) if t not in STOP and len(t) > 1]


def main():
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    need = {q['_id'] for q in qs}
    ctxs = {}
    for row in df.to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid not in need:
            continue
        c = row['context']
        ctxs[rid] = [(str(t), ' '.join(str(x) for x in list(ss)))
                     for t, ss in zip(list(c['title']), list(c['sentences']))]

    rt = LocalModel(size='1b')
    print('模型就绪', flush=True)

    out = {}
    for topk in TOPK:
        em_c = 0
        f1_s = 0.0
        t0 = time.time()
        for q in qs:
            paras = ctxs.get(q['_id']) or []
            qt = set(tokens(q['question']))
            scored = []
            for i, (title, text) in enumerate(paras):
                tt = set(tokens(title))
                overlap = len(qt & tt)
                scored.append((overlap, i, title, text))
            if topk:
                scored.sort(key=lambda x: (-x[0], x[1]))
                chosen = scored[:topk]
            else:
                chosen = [(0, i, t, s) for i, (t, s) in enumerate(paras)]
            ctx = '\n'.join(f'[{t}] {s[:400]}' for _, _, t, s in chosen)[:2200]
            res = rt.generate(PROMPT.format(ctx=ctx, q=q['question']), max_new_tokens=48)
            raw = res.get('raw_output') or ''
            try:
                ans = final_text(raw)
            except Exception:
                ans = raw.strip()
            em, f1 = answer_scores(ans, gold[q['_id']])
            em_c += int(em)
            f1_s += f1
        key = f'实体重排_前{topk}段' if topk else '原序_全部10段'
        out[key] = {'EM': round(em_c / len(qs), 3), 'F1': round(f1_s / len(qs), 4),
                    '耗时秒': round(time.time() - t0, 1)}
        print(f'{key}: EM={out[key]["EM"]} F1={out[key]["F1"]}', flush=True)

    (ROOT / '实验七' / '实体重排探针.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 实验七/实体重排探针.json')


if __name__ == '__main__':
    main()
