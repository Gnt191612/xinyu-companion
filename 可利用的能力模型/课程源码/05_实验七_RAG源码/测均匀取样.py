# -*- coding: utf-8 -*-
"""测「跨句均匀取样」的候选覆盖率，为目标上限选一个合适的值。"""
import re
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 准备工具 import read_rows   # noqa: E402

PREP = Path(r'D:\Homework_Archive\实验七\准备')
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
STOP = set('the a an of in on at to for is are was were which what who how why did does do '
           'both and or more than from by with as that this these those it its'.split())


def q_tokens(s):
    return {t for t in re.findall(r'[a-z0-9]+', s.lower()) if t not in STOP and len(t) > 1}


def spans_by_sentence(paras, question):
    qt = q_tokens(question)
    per_sent = []
    for _, text in paras:
        for s in re.split(r'(?<=[.!?])\s+', text):
            if not (qt & q_tokens(s)):
                continue
            toks = s.split()
            local, seen = [], set()
            for n in (1, 2, 3, 4, 5):
                for i in range(len(toks) - n + 1):
                    span = ' '.join(toks[i:i + n])
                    span = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9]+$', '', span).strip()
                    if not span or len(span) > 70:
                        continue
                    k = span.lower()
                    if k in seen:
                        continue
                    seen.add(k)
                    local.append(span)
            if local:
                per_sent.append(local)
    return per_sent


def spread(per_sent, cap):
    """跨句均匀取样。"""
    if not per_sent:
        return []
    idx = [0] * len(per_sent)
    out, seen = [], set()
    while len(out) < cap:
        progressed = False
        for i, lst in enumerate(per_sent):
            if idx[i] < len(lst):
                span = lst[idx[i]]
                idx[i] += 1
                progressed = True
                k = span.lower()
                if k not in seen:
                    seen.add(k)
                    out.append(span)
                    if len(out) >= cap:
                        return out
        if not progressed:
            break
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

    prepared = {q['_id']: spans_by_sentence(ctxs.get(q['_id']) or [], q['question']) for q in qs}
    for cap in (60, 100, 150, 200):
        hit = 0
        for q in qs:
            cands = spread(prepared[q['_id']], cap)
            g = str(gold[q['_id']]).lower()
            if any(g == c.lower() for c in cands):
                hit += 1
        print(f'均匀取样 {cap}: 精确覆盖 {hit}/100')


if __name__ == '__main__':
    main()
