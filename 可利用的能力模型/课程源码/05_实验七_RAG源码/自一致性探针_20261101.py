# -*- coding: utf-8 -*-
"""实验七：自一致性探针（直接调用 transformers，支持采样）。"""
import json
import re
import sys
from collections import Counter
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
N = 20
K = 5

PROMPT = ('根据下列段落回答问题，只输出最短的答案（一个词或一个短语），不要解释。\n\n'
          '段落：\n{ctx}\n\n问题：{q}\n答案：')


def norm_key(a):
    t = (a or '').strip().lower()
    t = re.sub(r'[^a-z0-9\u4e00-\u9fff ]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def extract(raw):
    """与既有流程一致的答案抽取：只取第一行/第一句。"""
    t = (raw or '').strip()
    t = re.split(r'\n', t)[0].strip()
    t = re.sub(r'^(答案|答|Answer)\s*[:：]\s*', '', t, flags=re.I)
    return t.strip(' "\'“”')


def main():
    import pandas as pd
    qs = read_rows(PREP / '正式HotpotQA' / 'questions_100.jsonl')[:N]
    gold = {r['_id']: r['answer'] for r in read_rows(PREP / '正式HotpotQA' / 'gold_100.jsonl')}
    need = {q['_id'] for q in qs}
    ctxs = {}
    for row in pd.read_parquet(PARQUET).to_dict('records'):
        rid = row.get('_id') or row.get('id')
        if rid in need:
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

    g_em = v_em = 0
    g_f1 = v_f1 = 0.0
    for q in qs:
        paras = ctxs.get(q['_id']) or []
        ctx = '\n'.join(f'[{t}] {s[:400]}' for t, s in paras)[:1800]
        prompt = tok.apply_chat_template(
            [{'role': 'user', 'content': PROMPT.format(ctx=ctx, q=q['question'])}],
            tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=1600).to('cuda')

        with torch.inference_mode():
            g = model.generate(**enc, do_sample=False, max_new_tokens=32,
                               pad_token_id=tok.eos_token_id)
            g_ans = extract(tok.decode(g[0][enc['input_ids'].shape[1]:],
                                       skip_special_tokens=True))
            em, f1 = answer_scores(g_ans, gold[q['_id']])
            g_em += int(em)
            g_f1 += f1

            votes = []
            for _ in range(K):
                s = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.9,
                                   max_new_tokens=32, pad_token_id=tok.eos_token_id)
                a = extract(tok.decode(s[0][enc['input_ids'].shape[1]:],
                                       skip_special_tokens=True))
                if a:
                    votes.append(a)
        if votes:
            cnt = Counter(norm_key(v) for v in votes)
            best = cnt.most_common(1)[0][0]
            rep = next(v for v in votes if norm_key(v) == best)
        else:
            rep = ''
        em2, f12 = answer_scores(rep, gold[q['_id']])
        v_em += int(em2)
        v_f1 += f12

    out = {'贪心': {'EM': round(g_em / N, 3), 'F1': round(g_f1 / N, 4)},
           f'自一致_k{K}': {'EM': round(v_em / N, 3), 'F1': round(v_f1 / N, 4)},
           '题数': N, '采样温度': 0.8}
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    (ROOT / '实验七' / '自一致性探针.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
