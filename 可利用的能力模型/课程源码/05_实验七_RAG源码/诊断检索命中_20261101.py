# -*- coding: utf-8 -*-
"""诊断：v2 的 Top-K 检索是否把含答案的片段召回。

对前 10 题检查：
  · 答案字符串是否出现在 Top-5 上下文
  · 出现在第几名
据此区分「检索问题」与「生成问题」。
"""
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))

import importlib.util
spec = importlib.util.spec_from_file_location('v2', ROOT / '实验七' / 'v2直接检索_20261101.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
from 准备工具 import read_rows   # noqa: E402


def main():
    qs = read_rows(m.PREP / '正式HotpotQA' / 'questions_100.jsonl')[:10]
    gold = {r['_id']: r['answer'] for r in read_rows(m.PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    docs, index, tok, emb = m.load_retriever()

    hit_any = 0
    ranks = []
    for q in qs:
        ans = str(gold[q['_id']])
        hits = m.search(index, tok, emb, q['question'], k=10)
        rank = None
        for r, (i, _) in enumerate(hits, 1):
            d = docs[i]
            blob = f"{d.get('title','')} {d.get('text','')}"
            if ans.lower() in blob.lower():
                rank = r
                break
        if rank:
            hit_any += 1
            ranks.append(rank)
        print(f"{q['_id'][:10]} gold={ans[:24]!r} -> 命中名次: {rank}")
    print(f'\nTop-10 内含答案: {hit_any}/10')
    if ranks:
        print('名次分布:', sorted(ranks))


if __name__ == '__main__':
    main()
