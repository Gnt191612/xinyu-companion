# -*- coding: utf-8 -*-
"""few-shot + 答案抽取：去掉输出中的「答案：」等前缀后再判分。

说明：答案抽取是生成式问答流水线的标准环节（与思考链切分同理），
不改变判分口径——判分仍用原 answer_scores 比较抽取出的答案。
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
FEWSHOT_N = 3


def clean_answer(text):
    """标准答案抽取：剥离常见前缀、序号、引号，只保留首行。

    注意：不能剥裸数字（会破坏「76」「5320 km」这类数字答案），
    只剥「1.」「2)」形式的列表序号。
    """
    t = (text or '').strip()
    t = re.split(r'\n', t)[0].strip()
    t = re.sub(r'^(答案|答|Answer)\s*[:：]\s*', '', t, flags=re.I)
    t = re.sub(r'^\d{1,2}[\.\)、]\s+', '', t)
    t = t.strip(' \t"\'“”「」《》')
    return t


def main():
    import pandas as pd
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    all_q = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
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

    shots = [(q, a) for q, a in pool if 1 <= len(a.split()) <= 3][:FEWSHOT_N]
    demo = '\n'.join(f'问题：{q}\n答案：{a}' for q, a in shots)

    PROMPT_FS = ('阅读下列段落回答问题，只输出最短答案。\n\n示例：\n' + demo +
                 '\n\n段落：\n{ctx}\n\n问题：{q}\n答案：')
    PROMPT_ZS = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
                 '段落：\n{ctx}\n\n问题：{q}\n答案：')

    rt = LocalModel(size='1b')
    print('模型就绪', flush=True)

    out = {}
    for name, tpl in (('zero-shot+抽取', PROMPT_ZS), ('3-shot+抽取', PROMPT_FS)):
        em_c = 0
        f1_s = 0.0
        raw_em = 0
        t0 = time.time()
        samples = []
        for q in qs:
            paras = ctxs.get(q['_id']) or []
            ctx = '\n'.join(f'[{t}] {s[:400]}' for t, s in paras)[:2000]
            res = rt.generate(tpl.format(ctx=ctx, q=q['question']), max_new_tokens=48)
            raw = res.get('raw_output') or ''
            try:
                base_ans = final_text(raw)
            except Exception:
                base_ans = raw.strip()
            ans = clean_answer(base_ans)
            em0, _ = answer_scores(base_ans, gold[q['_id']])
            em, f1 = answer_scores(ans, gold[q['_id']])
            raw_em += int(em0)
            em_c += int(em)
            f1_s += f1
            if len(samples) < 3:
                samples.append({'抽取后': ans[:40], 'gold': str(gold[q['_id']])[:30]})
        out[name] = {'EM': round(em_c / len(qs), 3), 'F1': round(f1_s / len(qs), 4),
                     '未抽取EM': round(raw_em / len(qs), 3),
                     '耗时秒': round(time.time() - t0, 1), '样例': samples}
        print(f'{name}: EM={out[name]["EM"]} (未抽取 {out[name]["未抽取EM"]}) '
              f'F1={out[name]["F1"]}', flush=True)
        for s in samples:
            print(f"    抽取后={s['抽取后']!r} gold={s['gold']!r}", flush=True)

    (ROOT / '实验七' / 'fewshot探针2.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 实验七/fewshot探针2.json')


if __name__ == '__main__':
    main()
