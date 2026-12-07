# -*- coding: utf-8 -*-
"""测候选集召回率：比较两种候选生成方式的覆盖率（仅统计，不跑模型）。"""
import re
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 准备工具 import read_rows   # noqa: E402

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
MAX_CAND = 60
STOP = set('the a an of in on at to for is are was were which what who how why did does do '
           'both and or more than from by with as that this these those it its'.split())


def q_tokens(s):
    return {t for t in re.findall(r'[a-z0-9]+', s.lower()) if t not in STOP and len(t) > 1}


def cand_ngram(paras, question):
    qt = q_tokens(question)
    sents = []
    for _, text in paras:
        for s in re.split(r'(?<=[.!?])\s+', text):
            if qt & q_tokens(s):
                sents.append(s)
    out, seen = [], set()
    for s in sents:
        toks = s.split()
        for n in (1, 2, 3, 4):
            for i in range(len(toks) - n + 1):
                span = ' '.join(toks[i:i + n]).strip(' ,.;:()"\'')
                span = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9]+$', '', span)
                if not span or len(span) > 70:
                    continue
                k = span.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(span)
                if len(out) >= MAX_CAND:
                    return out
    return out


def main():
    import pandas as pd
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    need = {q['_id'] for q in qs}
    ctxs = {}
    for row in pd.read_parquet(PARQUET).to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid in need:
            c = row['context']
            ctxs[rid] = [(str(t), ' '.join(str(x) for x in list(ss)))
                         for t, ss in zip(list(c['title']), list(c['sentences']))]

    for cap, label in ((60, 'n-gram 前60'), (200, 'n-gram 前200'), (0, 'n-gram 全部')):
        hit = 0
        for q in qs:
            paras = ctxs.get(q['_id']) or []
            if cap:
                cands = cand_ngram(paras, q['question'])
            else:
                global MAX_CAND
                MAX_CAND = 100000
                cands = cand_ngram(paras, q['question'])
                MAX_CAND = 60
            g = str(gold[q['_id']]).lower()
            if any(g == c.lower() for c in cands) or any(g in c.lower() for c in cands):
                hit += 1
        print(f'{label}: 覆盖 {hit}/100')


if __name__ == '__main__':
    main()
