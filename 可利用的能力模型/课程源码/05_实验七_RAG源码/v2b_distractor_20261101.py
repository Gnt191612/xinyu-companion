# -*- coding: utf-8 -*-
"""实验七 v2b：HotpotQA 官方 distractor 设置（给定 10 个段落作答）。

与 v2a（开放域，自有 Wiki 语料）的区别必须披露：
  · v2a 用自建 Wiki 语料检索 → 受语料覆盖限制，实测 10 题里仅 4 题答案在语料中
  · v2b 使用 HotpotQA 官方提供的 10 个候选段落（含 2 个 gold、8 个干扰）
    这是官方 distractor 评测设置，衡量「阅读器」能力，不是开放域检索能力

评测口径与 v1 完全一致（answer_scores、空预测计错、分母固定 100）。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\Users\37966\Desktop\Homework\高级人工智能')
sys.path.insert(0, str(ROOT / '准备工作'))
# pyarrow 仅存在于 准备工作/本地依赖
sys.path.insert(0, str(ROOT / '准备工作' / '本地依赖'))

from 本地CUDA运行时 import LocalModel   # noqa: E402
from 准备工具 import answer_scores, final_text, read_rows   # noqa: E402

E7 = next((p for p in (ROOT / '实验七', Path(r'D:\Homework_Archive\实验七'))
           if (p / '准备' / '正式HotpotQA' / 'questions_100.jsonl').exists()), None)
PREP = E7 / '准备'
OUT = ROOT / '实验七' / 'CUDA运行' / 'v2b_distractor100题_20261101'
PARQUET = Path(r'D:\Homework_Archive\共享资源\data\HotpotQA\validation.parquet')
MAX_NEW = 96

ANSWER_PROMPT = (
    '根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
    '段落：\n{ctx}\n\n问题：{q}\n答案：'
)


def load_contexts():
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    need = set(q['_id'] for q in read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl'))
    ctx = {}
    for row in df.to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid in need:
            c = row.get('context')
            ctx[rid] = c
    return ctx


def build_ctx(context, max_chars=2200):
    """context 来自 parquet：{'title': ndarray, 'sentences': ndarray}。"""
    parts = []
    if isinstance(context, dict):
        tv = context.get('title')
        sv = context.get('sentences')
        titles = [] if tv is None else list(tv)
        sents = [] if sv is None else list(sv)
        for t, ss in zip(titles, sents):
            try:
                txt = ' '.join(str(x) for x in list(ss))
            except Exception:
                txt = str(ss)
            parts.append(f'[{t}] ' + txt[:400])
    elif isinstance(context, (list, tuple)):
        for item in context:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                t, ss = item
                try:
                    txt = ' '.join(str(x) for x in list(ss))
                except Exception:
                    txt = str(ss)
                parts.append(f'[{t}] ' + txt[:400])
            else:
                parts.append(str(item)[:400])
    return '\n'.join(parts)[:max_chars]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    ctxs = load_contexts()
    print(f'题目 {len(qs)}，拿到段落的 {len(ctxs)}', flush=True)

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
            c = ctxs.get(q['_id'])
            ctx = build_ctx(c) if c is not None else ''
            try:
                res = rt.generate(ANSWER_PROMPT.format(ctx=ctx, q=q['question']),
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
                                 '有段落': c is not None,
                                 '耗时秒': round(time.time() - t0, 2),
                                 '协议': 'v2b distractor'}, ensure_ascii=False) + '\n')
            fo.flush()
            if i % 10 == 0:
                print(f'  [{i}/{len(todo)}]', flush=True)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(qs)
    scores = [answer_scores(r['prediction'], gold[r['sample_id']]) for r in rows]
    report = {
        '协议': 'v2b HotpotQA 官方 distractor（给定 10 段落）',
        '题数': n,
        '拿到段落数': sum(1 for r in rows if r['有段落']),
        '成功数': sum(1 for r in rows if r['prediction']),
        'EM': round(sum(s[0] for s in scores) / n, 4),
        'F1': round(sum(s[1] for s in scores) / n, 4),
        '平均耗时秒': round(sum(r['耗时秒'] for r in rows) / len(rows), 2) if rows else 0,
        '失败处理': '空预测计错，分母固定 100',
        '对比': {'v1_EM': 0.0, 'v1_F1': 0.025},
    }
    (OUT / '评测结果.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
