# -*- coding: utf-8 -*-
"""检查 Wiki 语料是否包含 HotpotQA 的答案实体，并抽样查看检索结果的样子。"""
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
    docs, index, tok, emb = m.load_retriever()
    print('语料条数:', len(docs))
    print('文档字段示例:', list(docs[0].keys()))
    print('首条标题:', str(docs[0].get('title'))[:60])

    qs = read_rows(m.PREP / '正式HotpotQA' / 'questions_100.jsonl')[:10]
    gold = {r['_id']: r['answer'] for r in read_rows(m.PREP / '正式HotpotQA' / 'gold_100.jsonl')}

    # 全语料字面包含检查
    blobs = [f"{d.get('title','')} {d.get('text','')}".lower() for d in docs]
    in_corpus = 0
    for q in qs:
        a = str(gold[q['_id']]).lower()
        found = any(a in b for b in blobs)
        in_corpus += int(found)
        print(f"  {a[:26]!r} 语料中存在: {found}")
    print(f'\n10 题答案在语料中的比例: {in_corpus}/10')

    # 抽样看检索长什么样
    q = qs[0]
    hits = m.search(index, tok, emb, q['question'], k=5)
    print('\n问题:', q['question'][:70])
    for r, (i, s) in enumerate(hits, 1):
        d = docs[i]
        print(f"  [{r}] score={s:.3f} title={str(d.get('title'))[:50]!r} 文本前60={str(d.get('text'))[:60]!r}")


if __name__ == '__main__':
    main()
